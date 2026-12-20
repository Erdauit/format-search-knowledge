"""The experiment log: one row per run, written to runs/experiment_log.csv.

  python scripts/experiment_log.py

Collects every training record (runs/train/*.json), every evaluation summary
(predictions/*.json) and every run started with Weights & Biases tracking (wandb/run-*,
the exact command and start time). A tracked run with no record of its own is listed as
"no result (stopped or failed)". Smoke runs used --wandb off and wrote no record.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["started", "kind", "name", "model", "setup", "split", "rank", "lr", "seed", "k", "pool", "steps",
           "trainable_params", "train_seconds", "peak_memory_gb", "free", "cd", "map", "mbr", "valid_rate",
           "latency_median_s", "latency_p90_s", "eval_seconds", "status", "command"]


def pool_of(name):
    return "synthetic+kazsandra" if name.endswith("_syn+kz") or "_syn+kz_" in name else "synthetic"


def relative(arg):
    return arg.replace(str(ROOT) + "\\", "").replace(str(ROOT) + "/", "").replace("\\", "/")


def main():
    tracked = {}
    for d in sorted((ROOT / "wandb").glob("run-*")):
        meta = d / "files" / "wandb-metadata.json"
        if meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            command = "python scripts/" + Path(m.get("program", "?")).name + " " + " ".join(relative(a) for a in m.get("args", []))
            config = (d / "files" / "config.yaml").read_text(encoding="utf-8")
            if "0.5B-Instruct" in config:  # same command, other model (FSK_MODEL=0.5b)
                command = "FSK_MODEL=0.5b " + command
            t = d.name[4:19]
            tracked[command] = f"{t[:4]}-{t[4:6]}-{t[6:8]} {t[9:11]}:{t[11:13]}"
    rows, used = [], set()

    def started(command, fallback):
        if command in tracked:
            used.add(command)
            return tracked[command]
        return fallback

    for p in sorted((ROOT / "runs" / "train").glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        train = " ".join(["data/train/train.csv"] + (["data/train/kazsandra.csv"] if pool_of(r["name"]) != "synthetic" else []))
        env = "FSK_MODEL=0.5b " if r["model"].endswith("0.5B-Instruct") else ""
        command = f"python scripts/train.py --setup {r['setup']} --rank {r['rank']} --lr {r['lr']:g} --seed {r['seed']} --train {train}"
        rows.append({"started": started(env + command, r.get("date", "")), "kind": "train", "name": r["name"], "model": r["model"],
                     "setup": r["setup"], "rank": r["rank"], "lr": r["lr"], "seed": r["seed"], "pool": pool_of(r["name"]),
                     "steps": r["steps"], "trainable_params": r["trainable_params"], "train_seconds": r["seconds"],
                     "peak_memory_gb": r["peak_memory_gb"], "status": "finished", "command": env + command})
    for p in sorted((ROOT / "predictions").glob("*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        if s["setup"] == "fs":
            command = f"python scripts/evaluate.py --setup fs --k {s['k']} --seed {s['seed']} --split {s['split']}"
        else:
            command = f"python scripts/evaluate.py --setup {s['setup']} --adapter {relative(s['adapter'])} --split {s['split']}"
        env = "FSK_MODEL=0.5b " if s["model"].endswith("0.5B-Instruct") else ""
        d = s["decoders"]
        free = d.get("free", {})
        rows.append({"started": started(env + command, s.get("date", "")), "kind": "eval", "name": s["name"], "model": s["model"],
                     "setup": s["setup"], "split": s["split"], "k": s["k"] or "", "seed": s["seed"],
                     "pool": "" if s["setup"] == "fs" else pool_of(Path(s["adapter"]).name),
                     "peak_memory_gb": s.get("peak_memory_gb", ""),
                     **{dec: round(d[dec]["mean_score"], 4) for dec in ("free", "cd", "map", "mbr") if dec in d},
                     "valid_rate": free.get("valid_rate", ""), "latency_median_s": round(free.get("latency_median_s", 0), 3) or "",
                     "latency_p90_s": round(free.get("latency_p90_s", 0), 3) or "", "eval_seconds": s["seconds"],
                     "status": "finished", "command": env + command})
    for command, start in tracked.items():
        if command not in used:
            rows.append({"started": start, "kind": "train" if "train.py" in command else "eval",
                         "status": "no result (stopped or failed)", "command": command})
    rows.sort(key=lambda r: str(r["started"]))
    out = ROOT / "runs" / "experiment_log.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs -> {out}")


if __name__ == "__main__":
    main()
