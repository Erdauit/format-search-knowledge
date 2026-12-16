"""Train a LoRA or QLoRA adapter on the training pool.

  python scripts/train.py --setup lora --rank 8 --lr 1e-4 --seed 0
  python scripts/train.py --setup qlora --rank 8 --lr 1e-4 --seed 0

Settings that are the same for every run (batch size, epochs, maximum length,
gradient checkpointing, warm-up) are in configs/train.json. Rank, learning rate
and seed come from the command line. Every run on one training pool takes the
same number of optimizer steps.

The adapter goes to checkpoints/<name>/ (not committed). The run record goes to
runs/train/<name>.json: settings, loss per step, tokens processed, time and
peak GPU memory.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import DATA, ROOT, read_csv  # noqa: E402
from fsk.model import MODEL, REVISION, load_base, load_tokenizer  # noqa: E402
from fsk.prompt import INSTRUCTION_VERSION  # noqa: E402
from fsk.train import LORA_TARGETS, batches, encode_example, step_count, summed_target_loss  # noqa: E402


def main(args):
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    name = args.name or f"{args.setup}_r{args.rank}_lr{args.lr:g}_s{args.seed}"
    torch.manual_seed(args.seed)

    tokenizer = load_tokenizer()
    rows = read_csv(args.train)
    examples, skipped = [], 0
    for row in rows:
        encoded = encode_example(tokenizer, row, config["max_length"])
        if encoded is None:
            skipped += 1
        else:
            examples.append(encoded)
    if not examples:
        sys.exit(f"No training examples in {args.train}.")
    steps = args.steps or step_count(len(examples), config["epochs"], config["batch_size"])
    plan = batches(examples, config["batch_size"], steps, args.seed)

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

    model.train()
    losses, tokens, target_tokens = [], 0, 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, batch in enumerate(plan, start=1):
        n_target = sum(len(answer) for _, answer in batch)
        total = 0.0
        for prompt, answer in batch:
            loss = summed_target_loss(model, prompt, answer) / n_target
            loss.backward()
            total += loss.item()
            tokens += len(prompt) + len(answer)
        target_tokens += n_target
        torch.nn.utils.clip_grad_norm_(trainable, config["max_grad_norm"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(round(total, 5))
        if step % args.log_every == 0 or step == steps:
            print(f"step {step}/{steps}  loss {total:.4f}  lr {scheduler.get_last_lr()[0]:.2e}", flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    out_dir = Path(args.checkpoints) / name
    model.save_pretrained(out_dir)
    record = {
        "name": name, "setup": args.setup, "rank": args.rank, "alpha": 2 * args.rank, "lr": args.lr,
        "seed": args.seed, "steps": steps, "config": config, "train_file": str(args.train),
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
    print(f"{steps} steps in {seconds:.0f} s, peak memory {record['peak_memory_gb']} GB -> {out_dir}, {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", choices=["lora", "qlora"], required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", default=str(DATA / "train" / "train.csv"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "train.json"))
    parser.add_argument("--steps", type=int, help="override the step count (smoke runs only)")
    parser.add_argument("--name")
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--runs", default=str(ROOT / "runs" / "train"))
    parser.add_argument("--log-every", type=int, default=10)
    main(parser.parse_args())
