"""Real Kazakh marketplace reviews from KazSAnDRA as extra training data, labeled by a model.

KazSAnDRA (Yeshpanov & Varol, 2024; CC BY 4.0) holds 180,064 Kazakh reviews from four domains.
We take the marketplace reviews rated 1 to 3 stars. Fresh model sessions keep only those that
complain about goods that arrived damaged, wrong or late (the scope of docs/labeling_guide.md),
label them and write a reference reply (docs/kazsandra_labeling.md). These are silver labels:
good enough for training, never used for evaluation. KazSAnDRA's domains (app store, online
library, maps, marketplaces) are excluded from test and validation (docs/data_sources.md).

  python scripts/kazsandra.py chunks   # data/external/kazsandra/*.csv -> chunks for the labelers
  python scripts/kazsandra.py build    # data/train/kazsandra/labels_N.jsonl -> data/train/kazsandra.csv

Download (git-ignored, into data/external/kazsandra/): 06_sc_train_ib.zip, 09_sc_valid.zip and
10_sc_test.zip from https://github.com/IS2AI/KazSAnDRA/tree/main/dataset, unpacked. Together
they hold every review with its original text, its score (0-4 for 1-5 stars) and its domain.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fsk.data import DATA, PUBLIC_COLUMNS, TRAIN_EXTRA_COLUMNS, label_errors, near_duplicates, write_csv  # noqa: E402

SOURCE = ROOT / "data" / "external" / "kazsandra"
FILES = ("06_sc_train_ib.csv", "09_sc_valid.csv", "10_sc_test.csv")
CHUNKS = SOURCE / "chunks"
LABELS = DATA / "train" / "kazsandra"
OUT = DATA / "train" / "kazsandra.csv"
SCORES = {"0": 1, "1": 2, "2": 3}  # file label -> stars; 4 and 5 stars are left out
N_CHUNKS = 5
PROMPT_VERSION = "kz-v1"
GENERATOR = "KazSAnDRA texts; labels and replies by claude-opus-5-5 (fresh agent sessions), 2026-12-18"


def reviews():
    """Marketplace reviews with 1 to 3 stars, one per distinct text, in custom_id order."""
    seen, out = set(), []
    for name in FILES:
        with open(SOURCE / name, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                text = row["text"].strip()
                if row["domain"] != "market" or row["label"] not in SCORES or not text or text in seen:
                    continue
                seen.add(text)
                out.append({"id": f"kz_{row['custom_id']}", "stars": SCORES[row["label"]], "text": text})
    return sorted(out, key=lambda r: r["id"])


def chunks(_args):
    rows = reviews()
    CHUNKS.mkdir(parents=True, exist_ok=True)
    size = -(-len(rows) // N_CHUNKS)
    for k in range(N_CHUNKS):
        part = rows[k * size:(k + 1) * size]
        with open(CHUNKS / f"chunk_{k + 1}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"chunk_{k + 1}: {len(part)} reviews")
    print(f"{len(rows)} reviews -> {CHUNKS}")


def build(args):
    texts = {r["id"]: r for r in reviews()}
    rows, problems, dropped = [], [], 0
    for k in range(1, N_CHUNKS + 1):
        expected = [json.loads(line)["id"] for line in open(CHUNKS / f"chunk_{k}.jsonl", encoding="utf-8")]
        path = LABELS / f"labels_{k}.jsonl"
        if not path.exists():
            problems.append(f"{path.name}: missing")
            continue
        items = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        if [i.get("id") for i in items] != expected:
            problems.append(f"{path.name}: ids differ from chunk_{k}")
        for item in items:
            if item.get("keep") != "yes":
                dropped += 1
                continue
            review = texts[item["id"]]
            row = {
                "id": item["id"], "text": review["text"], "split": "train", "source_type": "kazsandra",
                "source_ref": f"KazSAnDRA:{item['id'][3:]}", "collected_at": time.strftime("%Y-%m-%d"),
                "author_group": "kazsandra",
                "language": item.get("language", ""), "main_language": item.get("main_language") or "",
                "product": item.get("product", ""), "problem_type": item.get("problem_type", ""),
                "customer_request": item.get("customer_request", ""),
                "ambiguous": "true" if item.get("ambiguous") in (True, "true") else "false",
                "synthetic": "false",
                "raw_sha256": hashlib.sha256(review["text"].encode("utf-8")).hexdigest(),
                "notes": f"stars={review['stars']}",
                "generator": GENERATOR, "prompt_version": PROMPT_VERSION,
                "reference_reply": (item.get("reference_reply") or "").strip(),
            }
            errors = label_errors(row) + ([] if row["reference_reply"] else ["empty reply"])
            problems += [f"{item['id']}: {e}" for e in errors]
            rows.append(row)
    print(f"{len(rows)} kept, {dropped} out of scope, {len(problems)} problems")
    for line in problems[:30]:
        print("  " + line)
    if args.real:
        from fsk.data import read_table
        real = [r["text"] for r in read_table(args.real)]
        pairs = near_duplicates([r["text"] for r in rows], real)
        print(f"near duplicates with {len(real)} rows of {args.real}: {len(pairs)}")
        if pairs:
            problems.append("near duplicates with real complaints")
    if problems and not args.force:
        sys.exit("Nothing was written.")
    write_csv(OUT, rows, PUBLIC_COLUMNS + TRAIN_EXTRA_COLUMNS)
    print(f"-> {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("chunks", help="split the reviews into chunks for the labelers").set_defaults(run=chunks)
    b = sub.add_parser("build", help="collect the labels into data/train/kazsandra.csv")
    b.add_argument("--real", help="also check for near duplicates with this local file of real complaints")
    b.add_argument("--force", action="store_true", help="write even if there are problems")
    b.set_defaults(run=build)
    args = parser.parse_args()
    args.run(args)
