"""The preregistered selection on validation, then the final training runs.

  python scripts/select_config.py

Steps, in order (HYPOTHESES.md, sections 2 and 8):
1. LoRA, rank r in {8, 32} x learning rate in {1e-4, 3e-4}, seed 0, synthetic pool:
   train, then evaluate on validation;
2. the best (r, lr) once more on synthetic + KazSAnDRA, kept only if it scores higher;
3. few-shot, k in {3, 5} x exemplar seeds {0, 1, 2}, on validation;
4. map length normalization: sum or mean;
5. the final runs of the chosen setup: LoRA seeds 1 and 2, QLoRA seeds 0, 1, 2.

The score is the mean field exact match of the free decoder on validation.
Ties go to the smaller k, the smaller r, the smaller lr, the synthetic pool, sum.
A step whose output already exists is skipped, so the script can be re-run after a
stop. The choices are written to runs/selection.json before the final runs start.
It never touches the test set.
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = ROOT / "predictions"
CHECKPOINTS = ROOT / "checkpoints"
SYNTHETIC = [str(ROOT / "data" / "train" / "train.csv")]
JOINT = SYNTHETIC + [str(ROOT / "data" / "train" / "kazsandra.csv")]
GRID = [(8, 1e-4), (8, 3e-4), (32, 1e-4), (32, 3e-4)]
KS, SEEDS = (3, 5), (0, 1, 2)


def run(script, *args):
    print(">>", script, *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], check=True, cwd=ROOT)


def run_name(setup, r, lr, seed, pool):
    return f"{setup}_r{r}_lr{lr:g}_s{seed}" + ("_syn+kz" if pool == JOINT else "")


def train(setup, r, lr, seed, pool):
    name = run_name(setup, r, lr, seed, pool)
    if not (CHECKPOINTS / name / "adapter_config.json").exists():
        run("train.py", "--setup", setup, "--rank", r, "--lr", lr, "--seed", seed, "--train", *pool)
    return name


def evaluate(name, *args):
    """Validation summary of one run: evaluates it unless that was done already."""
    path = PREDICTIONS / f"{name}_val.json"
    if not path.exists():
        run("evaluate.py", *args, "--split", "val")
    return json.loads(path.read_text(encoding="utf-8"))["decoders"]


def score(decoders, decoder="free"):
    return decoders[decoder]["mean_score"]


def main():
    val = {}
    for r, lr in GRID:
        name = train("lora", r, lr, 0, SYNTHETIC)
        val[name] = evaluate(name, "--setup", "lora", "--adapter", CHECKPOINTS / name)
    r, lr = max(GRID, key=lambda g: (score(val[run_name("lora", *g, 0, SYNTHETIC)]), -g[0], -g[1]))

    joint = train("lora", r, lr, 0, JOINT)
    val[joint] = evaluate(joint, "--setup", "lora", "--adapter", CHECKPOINTS / joint)
    synthetic = run_name("lora", r, lr, 0, SYNTHETIC)
    pool = JOINT if score(val[joint]) > score(val[synthetic]) else SYNTHETIC

    for k in KS:
        for seed in SEEDS:
            val[f"fs_k{k}_s{seed}"] = evaluate(f"fs_k{k}_s{seed}", "--setup", "fs", "--k", k, "--seed", seed)
    fs_mean = {k: statistics.mean(score(val[f"fs_k{k}_s{s}"]) for s in SEEDS) for k in KS}
    k = max(KS, key=lambda k: (fs_mean[k], -k))

    chosen = [val[f"fs_k{k}_s{s}"] for s in SEEDS] + [val[run_name("lora", r, lr, 0, pool)]]
    norm = {d: statistics.mean(score(c, d) for c in chosen) for d in ("map", "map_mean")}
    map_decoder = "map_mean" if norm["map_mean"] > norm["map"] else "map"

    selection = {
        "rule": "mean field exact match of the free decoder on validation; ties to the smaller k, r, lr, "
                "the synthetic pool, sum",
        "validation_free_score": {name: score(d) for name, d in val.items()},
        "few_shot_mean_over_seeds": fs_mean,
        "map_normalization_scores": norm,
        "chosen": {"k": k, "rank": r, "lr": lr, "pool": "synthetic+kazsandra" if pool == JOINT else "synthetic",
                   "map_decoder": map_decoder},
    }
    out = ROOT / "runs" / "selection.json"
    out.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps(selection["chosen"]), "->", out, flush=True)

    for seed in (1, 2):
        train("lora", r, lr, seed, pool)
    for seed in SEEDS:
        train("qlora", r, lr, seed, pool)
    print("selection and final training runs done", flush=True)


if __name__ == "__main__":
    main()
