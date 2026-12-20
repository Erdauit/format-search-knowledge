"""Run one setup on validation (or on the smoke examples) with the four decoders.

  python scripts/evaluate.py --setup fs --k 5 --seed 0 --split val
  python scripts/evaluate.py --setup lora --adapter checkpoints/lora_r8_lr0.0001_s0 --split val
  python scripts/evaluate.py --setup qlora --adapter checkpoints/qlora_r8_lr0.0001_s0 --split val

Few-shot exemplars come from the synthetic training pool (data/train/train.csv), seeded by
--seed; for the smoke set they come from the smoke file, never the row itself.

The test set is refused until it is frozen (tag test-frozen) and the plan is
preregistered (tag preregistered): it is evaluated once, by --split test.

Writes <out>/<name>.jsonl (one line per complaint and decoder), <name>.logprobs.pt
(log p of the 819 answers per complaint) and <name>.json (summary).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import DATA, FROZEN_TAG, ROOT, git, read_csv  # noqa: E402
from fsk.decode import AnswerSpace, decode_all  # noqa: E402
from fsk.model import MODEL, REVISION, TAG, load_for_eval, load_tokenizer  # noqa: E402
from fsk.prompt import INSTRUCTION_VERSION, prompt_ids, sample_exemplars  # noqa: E402
from fsk.schema import FIELDS  # noqa: E402
from fsk.tracking import MODES, Tracker  # noqa: E402
from fsk.scoring import field_hallucinations, field_hits, in_schema, score  # noqa: E402

PREREGISTERED_TAG = "preregistered"
DECODERS = ["free", "cd", "map", "mbr"]
WARMUP = 5


def test_allowed():
    tags = set((git("tag", "--list") or "").split())
    return {FROZEN_TAG, PREREGISTERED_TAG} <= tags


def split_file(split):
    if split == "smoke":
        return DATA / "smoke" / "smoke.csv"
    return DATA / split / f"{split}.csv"


def gold(row):
    return {k: row[k] for k in FIELDS}


def summarize(records, decoders):
    out = {}
    for d in decoders:
        rs = [r for r in records if r["decoder"] == d]
        if not rs:
            continue
        valid = [r for r in rs if r["answer"] is not None]
        out[d] = {
            "n": len(rs),
            "mean_score": statistics.mean(r["score"] for r in rs),
            "valid_rate": len(valid) / len(rs),
            "accuracy_among_valid": statistics.mean(r["score"] for r in valid) if valid else None,
            "in_schema_rate": statistics.mean(r["in_schema"] for r in rs),
            "field_accuracy": {k: statistics.mean(r["hits"][k] for r in rs) for k in FIELDS},
        }
        if "deficit" in rs[0]:
            out[d]["mean_deficit"] = statistics.mean(r["deficit"] for r in rs)
        if "seconds" in rs[0]:
            times = sorted(r["seconds"] for r in rs[WARMUP:] or rs)
            out[d]["latency_median_s"] = statistics.median(times)
            out[d]["latency_p90_s"] = times[min(len(times) - 1, int(0.9 * len(times)))]
    return out


def main(args):
    if args.split == "test" and not test_allowed():
        sys.exit(f"The test set is evaluated once, after the tags {FROZEN_TAG} and {PREREGISTERED_TAG} exist.")
    decoders = args.decoders.split(",")
    rows = read_csv(split_file(args.split))
    if args.limit:
        rows = rows[:args.limit]
    pool = []
    if args.setup == "fs":
        pool = read_csv(split_file("smoke") if args.split == "smoke" else DATA / "train" / "train.csv")

    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    tokenizer = load_tokenizer()
    torch.cuda.reset_peak_memory_stats()
    model = load_for_eval(args.setup, args.adapter, dtype)
    space = AnswerSpace(tokenizer)

    def prompt_for(row):
        if args.setup != "fs":
            return prompt_ids(tokenizer, row["text"]), 0
        candidates = [r for r in pool if r["id"] != row["id"]]
        exemplars = sample_exemplars(candidates, args.k, args.seed)
        with_ex = prompt_ids(tokenizer, row["text"], exemplars)
        return with_ex, len(with_ex) - len(prompt_ids(tokenizer, row["text"]))

    if "free" in decoders:  # warm-up, so that latency is measured on a warm GPU
        for row in rows[:WARMUP]:
            decode_all(model, tokenizer, prompt_for(row)[0], space, {"free"})

    name = args.name or (f"{TAG}{args.setup}_k{args.k}_s{args.seed}" if args.setup == "fs"
                         else Path(args.adapter).name) + f"_{args.split}"
    records, logprobs, delta_l = [], [], []
    start = time.perf_counter()
    for i, row in enumerate(rows, start=1):
        prompt, extra = prompt_for(row)
        delta_l.append(extra)
        results = decode_all(model, tokenizer, prompt, space, set(decoders), args.batch_size)
        if "_logprobs" in results:
            logprobs.append(results.pop("_logprobs"))
        for decoder, result in results.items():
            answer = result["answer"]
            records.append({
                "id": row["id"], "decoder": decoder, "answer": answer, "score": score(answer, gold(row)),
                "hits": field_hits(answer, gold(row)), "in_schema": in_schema(answer),
                "field_hallucinations": field_hallucinations(answer, gold(row)), "prompt_tokens": len(prompt),
                **{k: v for k, v in result.items() if k != "answer"},
            })
        if i % 10 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} complaints, {time.perf_counter() - start:.0f} s", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if logprobs:
        torch.save({"ids": [r["id"] for r in rows], "logprobs": torch.stack(logprobs)}, out / f"{name}.logprobs.pt")
    decoder_names = [d for d in ["free", "cd", "map", "map_mean", "mbr"] if any(r["decoder"] == d for r in records)]
    summary = {
        "name": name, "setup": args.setup, "split": args.split, "k": args.k if args.setup == "fs" else 0,
        "seed": args.seed, "adapter": args.adapter, "dtype": args.dtype, "batch_size": args.batch_size,
        "n": len(rows), "decoders": summarize(records, decoder_names),
        "mean_exemplar_tokens": statistics.mean(delta_l) if delta_l else 0,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "seconds": round(time.perf_counter() - start, 1), "model": MODEL, "revision": REVISION,
        "instruction_version": INSTRUCTION_VERSION, "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tracker = Tracker(args.wandb, name, group=f"eval_{args.split}", job_type="eval", directory=ROOT,
                      config={k: v for k, v in summary.items() if k not in ("decoders", "name")})
    tracker.summary({"decoders": summary["decoders"], "mean_exemplar_tokens": summary["mean_exemplar_tokens"],
                     "peak_memory_gb": summary["peak_memory_gb"], "seconds": summary["seconds"]})
    tracker.finish()
    for d, s in summary["decoders"].items():
        print(f"{d:<9} score {s['mean_score']:.3f}  valid {s['valid_rate']:.2f}")
    print(f"-> {out / name}.*")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", choices=["fs", "lora", "qlora"], required=True)
    parser.add_argument("--split", choices=["smoke", "val", "test"], required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adapter")
    parser.add_argument("--decoders", default=",".join(DECODERS))
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16",
                        help="fp32 only for the precision check; qlora always computes in bf16")
    parser.add_argument("--batch-size", type=int, default=16, help="answers per forward pass in map/mbr; keep fixed")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--name")
    parser.add_argument("--out", default=str(ROOT / "predictions"))
    parser.add_argument("--wandb", choices=MODES, default="auto",
                        help="the summary (numbers only) to Weights & Biases; auto: online if logged in, else offline")
    main(parser.parse_args())
