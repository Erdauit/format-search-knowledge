"""Every preregistered statistic that the saved predictions allow.

  python scripts/analyze.py --split val     # validation: seed 0 of LoRA, no QLoRA
  python scripts/analyze.py --split test    # after the single test run

The run names come from the choices in runs/selection.json. Writes
runs/analysis_<split>.json and prints the main numbers.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.analysis import analyze, load_run  # noqa: E402
from fsk.data import DATA, ROOT, read_csv  # noqa: E402
from fsk.model import load_tokenizer  # noqa: E402
from fsk.train import language_group  # noqa: E402

SEEDS = (0, 1, 2)


def run_names(chosen):
    suffix = "_syn+kz" if chosen["pool"] != "synthetic" else ""
    names = {"fs": [f"fs_k{chosen['k']}_s{s}" for s in SEEDS]}
    for setup in ("lora", "qlora"):
        names[setup] = [f"{setup}_r{chosen['rank']}_lr{chosen['lr']:g}_s{s}{suffix}" for s in SEEDS]
    return names


def main(args):
    chosen = json.loads(Path(args.selection).read_text(encoding="utf-8"))["chosen"]
    setups = {}
    for setup, names in run_names(chosen).items():
        paths = [ROOT / "predictions" / f"{n}_{args.split}.jsonl" for n in names]
        runs = [load_run(p) for p in paths if p.exists()]
        if runs:
            setups[setup] = runs
            print(f"{setup}: {len(runs)} run(s)")
    gold = {r["id"]: r for r in read_csv(DATA / args.split / f"{args.split}.csv")}
    groups = {}
    for i, row in gold.items():
        groups.setdefault(language_group(row), []).append(i)
    groups = {g: sorted(v) for g, v in groups.items()}
    result = analyze(setups, gold, groups, chosen["map_decoder"], load_tokenizer())
    result["chosen"], result["split"] = chosen, args.split
    out = ROOT / "runs" / f"analysis_{args.split}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{'setup':<7}{'group':<5}{'free':>7}{'cd':>7}{'map':>7}{'mbr':>7}   free 95% CI")
    for setup, table in result["setups"].items():
        for g in ("all", "kk", "ru"):
            if g in table:
                sc, c = table[g]["score"], table[g]["free_ci"]["ci95"]
                print(f"{setup:<7}{g:<5}{sc['free']:7.3f}{sc['cd']:7.3f}{sc['map']:7.3f}{sc['mbr']:7.3f}   [{c[0]:.3f}, {c[1]:.3f}]")
    for h in ("H1", "H4"):
        if h in result:
            r = result[h]
            print(f"{h}: {r['estimate']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]")
    print("->", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--selection", default=str(ROOT / "runs" / "selection.json"))
    main(parser.parse_args())
