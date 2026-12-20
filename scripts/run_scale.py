"""Exploratory size check after the test: the frozen setups on Qwen2.5-0.5B-Instruct.

  python scripts/run_scale.py

Same settings as the final 1.5B runs (runs/selection.json), not re-tuned: LoRA and QLoRA
with the chosen rank, learning rate and pool, training seed 0; few-shot with the chosen k
and exemplar set 0; all decoders; the test set. Everything runs with FSK_MODEL=0.5b, so
every adapter and prediction file starts with 0.5b_ and nothing of the 1.5B runs is touched.
A step whose output exists is skipped, so a stopped run can be resumed.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIZE = "0.5b"
SEED = 0


def run(script, *args):
    print(">>", script, *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], check=True, cwd=ROOT,
                   env={**os.environ, "FSK_MODEL": SIZE})


def main():
    chosen = json.loads((ROOT / "runs" / "selection.json").read_text(encoding="utf-8"))["chosen"]
    if chosen["pool"] != "synthetic+kazsandra":
        raise SystemExit("this runner expects the synthetic + KazSAnDRA pool")
    pool = [ROOT / "data" / "train" / "train.csv", ROOT / "data" / "train" / "kazsandra.csv"]
    adapters = {setup: f"{SIZE}_{setup}_r{chosen['rank']}_lr{chosen['lr']:g}_s{SEED}_syn+kz"
                for setup in ("lora", "qlora")}
    for setup, name in adapters.items():
        if (ROOT / "checkpoints" / name).exists():
            print("trained already:", name, flush=True)
            continue
        run("train.py", "--setup", setup, "--rank", chosen["rank"], "--lr", chosen["lr"], "--seed", SEED,
            "--train", *pool)
    jobs = [(f"{SIZE}_fs_k{chosen['k']}_s{SEED}", ["--setup", "fs", "--k", chosen["k"], "--seed", SEED])]
    jobs += [(name, ["--setup", setup, "--adapter", ROOT / "checkpoints" / name]) for setup, name in adapters.items()]
    for name, args in jobs:
        if (ROOT / "predictions" / f"{name}_test.json").exists():
            print("done already:", name, flush=True)
            continue
        run("evaluate.py", *args, "--split", "test")
    print("size check done", flush=True)


if __name__ == "__main__":
    main()
