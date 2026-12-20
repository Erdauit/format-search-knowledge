"""Latency of one request with and without merging the LoRA adapter (exploratory, after the test).

Unmerged, PEFT runs B·(A·x) next to every adapted projection: 196 extra pairs of small matrix
products per generated token. Merged, W0 + (alpha/r)·B·A is one matrix and costs what the base
model costs. Measured on validation complaints, greedy generation, batch size 1, in one process.

    python scripts/latency.py --adapter checkpoints/lora_r32_lr0.0003_s0_syn+kz
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsk.data import DATA, read_csv  # noqa: E402
from fsk.decode import generate  # noqa: E402
from fsk.model import load_for_eval, load_tokenizer  # noqa: E402
from fsk.prompt import prompt_ids, sample_exemplars  # noqa: E402

WARMUP = 5


def measure(model, tokenizer, prompts):
    for p in prompts[:WARMUP]:
        generate(model, tokenizer, p)
    seconds, tokens = [], []
    for p in prompts:
        torch.cuda.synchronize()
        t = time.perf_counter()
        _, n = generate(model, tokenizer, p)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - t)
        tokens.append(n)
    return {"request_s_median": statistics.median(seconds),
            "ms_per_token_median": 1000 * statistics.median(s / max(1, n) for s, n in zip(seconds, tokens)),
            "new_tokens_median": statistics.median(tokens),
            "prompt_tokens_median": statistics.median(len(p) for p in prompts)}


def main(args):
    tokenizer = load_tokenizer()
    rows = read_csv(DATA / "val" / "val.csv")
    pool = read_csv(DATA / "train" / "train.csv")
    plain = [prompt_ids(tokenizer, r["text"]) for r in rows]
    with_ex = [prompt_ids(tokenizer, r["text"], sample_exemplars(pool, args.k, args.seed)) for r in rows]
    out = {}
    model = load_for_eval("fs")
    out["fs"] = measure(model, tokenizer, with_ex)
    del model
    torch.cuda.empty_cache()
    model = load_for_eval("lora", args.adapter)
    out["lora_unmerged"] = measure(model, tokenizer, plain)
    model = model.merge_and_unload().eval()
    out["lora_merged"] = measure(model, tokenizer, plain)
    for k, v in out.items():
        print(f"{k:<14} {v['request_s_median']:.2f} s/request  {v['ms_per_token_median']:.1f} ms/token  "
              f"{v['new_tokens_median']:.0f} new, {v['prompt_tokens_median']:.0f} prompt tokens")
    Path(args.out).write_text(json.dumps({"adapter": args.adapter, "k": args.k, "n": len(rows), **out}, indent=2),
                              encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "runs" / "latency_merge.json"))
    main(parser.parse_args())
