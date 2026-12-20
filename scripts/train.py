"""Train a LoRA or QLoRA adapter on the training pool.

  python scripts/train.py --setup lora --rank 8 --lr 1e-4 --seed 0
  python scripts/train.py --setup qlora --rank 8 --lr 1e-4 --seed 0
  python scripts/train.py --setup lora --rank 8 --lr 1e-4 --seed 0 \
      --train data/train/train.csv data/train/kazsandra.csv     # name ends in _syn+kz

Settings that are the same for every run (batch size, number of optimizer steps,
maximum length, gradient checkpointing, warm-up) are in configs/train.json. Rank,
learning rate, seed and the training files come from the command line. Every run
takes the same number of optimizer steps (180, two epochs of the synthetic pool),
whichever training pool it uses, so pools are compared at equal compute.

The adapter goes to checkpoints/<name>/ (not committed). The run record goes to
runs/train/<name>.json: settings, loss per step, tokens processed, time and
peak GPU memory.

Watching a run: every step's loss, learning rate, gradient norm, speed and GPU
memory go to Weights & Biases (--wandb, see fsk/tracking.py; numbers only, never
text). With --monitor, the loss on the answer tokens (JSON line and blank line) of
a labeled file is measured every --monitor-every steps, overall and per language
group; by default the validation file once it exists. It is for watching only: the
number of steps is fixed, and its time is left out of the measured training time.
"""
import argparse
import json
from collections import Counter
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import DATA, ROOT, read_csv  # noqa: E402
from fsk.model import MODEL, REVISION, TAG, load_base, load_tokenizer  # noqa: E402
from fsk.prompt import INSTRUCTION_VERSION  # noqa: E402
from fsk.tracking import MODES, Tracker  # noqa: E402
from fsk.train import LORA_TARGETS, answer_loss, batches, encode_answer, encode_example, language_group, summed_target_loss  # noqa: E402


POOL_TAGS = {"train.csv": "syn", "kazsandra.csv": "kz"}


def pool_suffix(files):
    """'' for the default synthetic pool, else e.g. '_syn+kz', so run names show the pool."""
    names = [Path(f).name for f in files]
    if names == ["train.csv"]:
        return ""
    return "_" + "+".join(POOL_TAGS.get(n, Path(n).stem) for n in names)


def main(args):
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    name = args.name or f"{TAG}{args.setup}_r{args.rank}_lr{args.lr:g}_s{args.seed}{pool_suffix(args.train)}"
    torch.manual_seed(args.seed)

    tokenizer = load_tokenizer()
    rows = [row for path in args.train for row in read_csv(path)]
    examples, skipped = [], 0
    for row in rows:
        encoded = encode_example(tokenizer, row, config["max_length"])
        if encoded is None:
            skipped += 1
        else:
            examples.append(encoded)
    if not examples:
        sys.exit(f"No training examples in {', '.join(args.train)}.")
    steps = args.steps or config["steps"]
    plan = batches(examples, config["batch_size"], steps, args.seed)
    monitor = []
    if args.monitor and Path(args.monitor).exists():
        monitor = [(*encode_answer(tokenizer, r), language_group(r)) for r in read_csv(args.monitor)]
        print(f"monitor: answer loss on {len(monitor)} complaints of {args.monitor} every {args.monitor_every} steps")
    train_files = [str(Path(t).relative_to(ROOT)) if Path(t).is_relative_to(ROOT) else str(t) for t in args.train]
    train_sources = dict(sorted(Counter(r.get("source_type", "") for r in rows).items()))

    torch.cuda.reset_peak_memory_stats()
    model = load_base(quantized=(args.setup == "qlora"))
    model.config.use_cache = False
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=config["lora_dropout"], bias="none",
                      target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=config["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, round(config["warmup_ratio"] * steps), steps)
    memory_loaded = torch.cuda.memory_allocated() / 1e9
    tracker = Tracker(args.wandb, name, group=f"train_{args.setup}", job_type="train", directory=ROOT, config={
        "setup": args.setup, "rank": args.rank, "alpha": 2 * args.rank, "lr": args.lr, "seed": args.seed,
        "steps": steps, **config, "train_files": train_files, "train_sources": train_sources,
        "examples": len(examples), "trainable_params": n_trainable, "monitor_file": args.monitor if monitor else None,
        "monitor_complaints": len(monitor), "model": MODEL, "revision": REVISION})

    monitored = []
    def watch(step):
        if not monitor:
            return 0.0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        values = answer_loss(model, monitor)
        monitored.append({"step": step, **{k: round(v, 5) for k, v in values.items()}})
        tracker.log({f"monitor/answer_loss_{k}": v for k, v in values.items()}, step=step)
        print(f"step {step}/{steps}  monitor answer loss " + "  ".join(f"{k} {v:.4f}" for k, v in values.items()), flush=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    model.train()
    losses, grad_norms, tokens, target_tokens = [], [], 0, 0
    watch(0)  # before the clock starts
    monitor_seconds = 0.0
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, batch in enumerate(plan, start=1):
        step_start = time.perf_counter()
        n_target = sum(len(answer) for _, answer in batch)
        n_tokens = sum(len(prompt) + len(answer) for prompt, answer in batch)
        total = 0.0
        for prompt, answer in batch:
            loss = summed_target_loss(model, prompt, answer) / n_target
            loss.backward()
            total += loss.item()
        tokens += n_tokens
        target_tokens += n_target
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, config["max_grad_norm"]))
        lr = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(round(total, 5))
        grad_norms.append(round(grad_norm, 4))
        step_seconds = time.perf_counter() - step_start
        tracker.log({"train/loss": total, "train/lr": lr, "train/grad_norm": grad_norm,
                     "train/step_seconds": step_seconds, "train/tokens_per_second": n_tokens / step_seconds,
                     "train/target_tokens": n_target,
                     "gpu/memory_gb": torch.cuda.memory_allocated() / 1e9,
                     "gpu/peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9}, step=step)
        if step % args.log_every == 0 or step == steps:
            print(f"step {step}/{steps}  loss {total:.4f}  lr {lr:.2e}  grad norm {grad_norm:.3f}", flush=True)
        if step % args.monitor_every == 0 or step == steps:
            monitor_seconds += watch(step)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start - monitor_seconds

    out_dir = Path(args.checkpoints) / name
    model.save_pretrained(out_dir)
    record = {
        "name": name, "setup": args.setup, "rank": args.rank, "alpha": 2 * args.rank, "lr": args.lr,
        "seed": args.seed, "steps": steps, "config": config, "train_files": train_files,
        "train_sources": train_sources, "monitor_file": args.monitor if monitor else None, "monitor": monitored,
        "grad_norms": grad_norms, "seconds_excludes_monitor": round(monitor_seconds, 1),
        "examples": len(examples), "skipped_too_long": skipped, "trainable_params": n_trainable,
        "tokens_processed": tokens, "target_tokens": target_tokens, "seconds": round(seconds, 1),
        "seconds_per_step": round(seconds / steps, 3), "memory_after_load_gb": round(memory_loaded, 3),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3), "losses": losses,
        "model": MODEL, "revision": REVISION, "instruction_version": INSTRUCTION_VERSION,
        "adapter": str(out_dir), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    path = Path(args.runs) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tracker.summary({"seconds": record["seconds"], "seconds_per_step": record["seconds_per_step"],
                     "peak_memory_gb": record["peak_memory_gb"], "tokens_processed": tokens,
                     "final_loss_mean_last10": sum(losses[-10:]) / len(losses[-10:])})
    tracker.finish()
    print(f"{steps} steps in {seconds:.0f} s, peak memory {record['peak_memory_gb']} GB -> {out_dir}, {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", choices=["lora", "qlora"], required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", nargs="+", default=[str(DATA / "train" / "train.csv")],
                        help="one or more training CSV files, joined (default: the synthetic pool)")
    parser.add_argument("--config", default=str(ROOT / "configs" / "train.json"))
    parser.add_argument("--steps", type=int, help="override the step count (smoke runs only)")
    parser.add_argument("--name")
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--runs", default=str(ROOT / "runs" / "train"))
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--wandb", choices=MODES, default="auto",
                        help="auto: online if `wandb login` was done on this machine, else offline")
    parser.add_argument("--monitor", default=str(DATA / "val" / "val.csv"),
                        help="labeled CSV whose answer loss is watched (default: validation, if it exists)")
    parser.add_argument("--monitor-every", type=int, default=30)
    main(parser.parse_args())
