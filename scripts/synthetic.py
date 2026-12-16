"""Slots for synthetic training complaints, and the training file built from them.

  python scripts/synthetic.py spec     writes data/train/synthetic/spec_N.jsonl
  python scripts/synthetic.py build    checks batch_N.jsonl and writes data/train/train.csv

Generators get docs/synthetic_generation.md and one spec file each, and write
batch_N.jsonl next to it. The label distribution is designed here, not copied
from any real data: languages in equal parts, problem types in equal parts,
requests by problem type, and a twist (a rule of the labeling guide to
exercise) in about 40% of the slots.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import DATA, PUBLIC_COLUMNS, TRAIN_EXTRA_COLUMNS, label_errors, write_csv  # noqa: E402
from fsk.schema import ALLOWED  # noqa: E402

FOLDER = DATA / "train" / "synthetic"
PROMPT_VERSION = "synth-v1"
GENERATOR = "claude-opus-5-5 (fresh agent sessions), 2026-12-16"
SEED = 20261216

REQUESTS = {
    "damaged": {"refund": 30, "replacement": 25, "compensation": 10, "none": 25, "status_update": 5, "other": 5},
    "wrong_item": {"replacement": 30, "refund": 25, "compensation": 5, "none": 25, "status_update": 5, "other": 10},
    "late": {"status_update": 35, "cancel_order": 15, "refund": 15, "none": 25, "compensation": 5, "other": 5},
}
CHANNELS = ["post", "comment", "message", "review"]
LENGTHS = {"short": 30, "medium": 50, "long": 20}


def twists_for(slot):
    """Twists that fit a slot's labels."""
    p, r, product, lang = slot["problem_type"], slot["customer_request"], slot["product"], slot["language"]
    out = ["two_problems"]
    if p != "damaged":
        out.append("packaging_only")
    if r not in ("none", "other"):
        out += ["two_requests", "reported_request"]
    if r == "none":
        out.append("readers_question")
    if product in ("food", "other"):
        out.append("seller_names_product")
    if lang == "kk":
        out.append("loanwords")
    if p in ("late", "damaged"):
        out.append("sender")
    if p == "late":
        out.append("never_arrived")
    if p == "wrong_item":
        out.append("incomplete")
    if p == "damaged" and product == "food":
        out.append("spoiled_food")
    if p == "damaged" and product in ("electronics", "home_appliances", "kids_toys", "auto"):
        out.append("not_working")
    return out


def weighted(rng, weights):
    keys = list(weights)
    return rng.choices(keys, [weights[k] for k in keys])[0]


def make_slots(n, seed=SEED):
    rng = random.Random(seed)
    products = {p: (2.5 if p == "unknown" else 1.0) for p in ALLOWED["product"]}
    slots = []
    for i in range(1, n + 1):
        language = ["kk", "ru", "mixed"][(i - 1) % 3]
        main = ("kk" if rng.random() < 0.7 else "ru") if language == "mixed" else ""
        problem = ALLOWED["problem_type"][rng.randrange(3)]
        slot = {"id": f"tr_{i:05d}", "language": language, "main_language": main,
                "product": weighted(rng, products), "problem_type": problem,
                "customer_request": weighted(rng, REQUESTS[problem]),
                "channel": rng.choice(CHANNELS), "length": weighted(rng, LENGTHS), "twist": ""}
        if rng.random() < 0.4:
            slot["twist"] = rng.choice(twists_for(slot))
        slots.append(slot)
    rng.shuffle(slots)  # so that no batch is ordered by language
    return slots


def spec(args):
    slots = make_slots(args.n)
    FOLDER.mkdir(parents=True, exist_ok=True)
    size = -(-len(slots) // args.batches)
    for b in range(args.batches):
        part = sorted(slots[b * size:(b + 1) * size], key=lambda s: s["id"])
        with open(FOLDER / f"spec_{b + 1}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for slot in part:
                f.write(json.dumps(slot, ensure_ascii=False) + "\n")
        print(f"spec_{b + 1}.jsonl: {len(part)} slots")
    for field in ("language", "problem_type", "customer_request", "product", "twist"):
        print(field, dict(Counter(s[field] or "-" for s in slots).most_common()))


def build(args):
    rows, problems, skipped = [], [], []
    for spec_path in sorted(FOLDER.glob("spec_*.jsonl")):
        batch_path = spec_path.with_name(spec_path.name.replace("spec_", "batch_"))
        slots = [json.loads(line) for line in open(spec_path, encoding="utf-8")]
        if not batch_path.exists():
            problems.append(f"{batch_path.name} missing")
            continue
        made = {}
        for line in open(batch_path, encoding="utf-8"):
            if line.strip():
                item = json.loads(line)
                made[item["id"]] = item
        for slot in slots:
            item = made.get(slot["id"])
            if item is None:
                problems.append(f"{slot['id']}: not generated")
                continue
            if "skip" in item:
                skipped.append(f"{slot['id']}: {item['skip']}")
                continue
            if not item.get("text", "").strip() or not item.get("reference_reply", "").strip():
                problems.append(f"{slot['id']}: empty text or reply")
                continue
            row = {
                "id": slot["id"], "text": item["text"].strip(), "split": "train", "source_type": "synthetic",
                "source_ref": f"synthetic:{PROMPT_VERSION}", "collected_at": time.strftime("%Y-%m-%d"),
                "author_group": f"synthetic_{spec_path.stem.split('_')[1]}",
                "language": slot["language"], "main_language": slot["main_language"],
                "product": slot["product"], "problem_type": slot["problem_type"],
                "customer_request": slot["customer_request"], "ambiguous": "false", "synthetic": "true",
                "raw_sha256": hashlib.sha256(item["text"].strip().encode("utf-8")).hexdigest(),
                "notes": f"channel={slot['channel']}; length={slot['length']}; twist={slot['twist'] or '-'}",
                "generator": GENERATOR, "prompt_version": PROMPT_VERSION,
                "reference_reply": item["reference_reply"].strip(),
            }
            problems += [f"{slot['id']}: {e}" for e in label_errors(row)]
            rows.append(row)
    print(f"{len(rows)} rows, {len(skipped)} skipped, {len(problems)} problems")
    for line in (problems + skipped)[:30]:
        print("  " + line)
    if problems and not args.force:
        sys.exit("Nothing was written.")
    rows.sort(key=lambda r: r["id"])
    write_csv(DATA / "train" / "train.csv", rows, PUBLIC_COLUMNS + TRAIN_EXTRA_COLUMNS)
    print(f"-> {DATA / 'train' / 'train.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("spec")
    p.add_argument("--n", type=int, default=720)
    p.add_argument("--batches", type=int, default=6)
    p = commands.add_parser("build")
    p.add_argument("--force", action="store_true", help="write even with problems (they are left out)")
    args = parser.parse_args()
    {"spec": spec, "build": build}[args.command](args)
