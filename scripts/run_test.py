"""The single test evaluation: every final model with all four decoders.

  python scripts/run_test.py

Reads the choices in runs/selection.json (scripts/select_config.py) and evaluates
few-shot with the chosen k and exemplar seeds 0, 1, 2, and the chosen LoRA and
QLoRA setup with training seeds 0, 1, 2, on data/test/test.csv. evaluate.py refuses
the test set until the tags test-frozen and preregistered exist. A model whose
predictions exist already is skipped, so a stopped run can be resumed; nothing
is ever evaluated twice.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (0, 1, 2)


def run(*args):
    print(">>", *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), *map(str, args)], check=True, cwd=ROOT)


def main():
    chosen = json.loads((ROOT / "runs" / "selection.json").read_text(encoding="utf-8"))["chosen"]
    suffix = "_syn+kz" if chosen["pool"] != "synthetic" else ""
    jobs = [(f"fs_k{chosen['k']}_s{s}", ["--setup", "fs", "--k", chosen["k"], "--seed", s]) for s in SEEDS]
    for setup in ("lora", "qlora"):
        for s in SEEDS:
            name = f"{setup}_r{chosen['rank']}_lr{chosen['lr']:g}_s{s}{suffix}"
            jobs.append((name, ["--setup", setup, "--adapter", ROOT / "checkpoints" / name]))
    for name, args in jobs:
        if (ROOT / "predictions" / f"{name}_test.json").exists():
            print("done already:", name, flush=True)
            continue
        run(*args, "--split", "test")
    print("test evaluation done", flush=True)


if __name__ == "__main__":
    main()
