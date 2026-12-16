"""Build data/test/test.csv and data/val/val.csv from the labeling sheet.

Takes the rows of data/raw/labeling.xlsx with keep=yes, checks their labels,
splits them by author_group so that no author is in both sets, shuffles each set
with a fixed seed and numbers it (t_0001, v_0001, ...). The calibration
complaints of the annotators (data/raw/annotation/calibration.txt) go to
validation, because their labels were discussed.

It can be re-run while you are still collecting. It refuses to run once the test
set is frozen (git tag test-frozen). After it, run scripts/check_data.py.
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import (  # noqa: E402
    DATA, EVAL_SOURCES, FROZEN_TAG, PUBLIC_COLUMNS, RAW, SEED, label_errors,
    read_table, split_by_group, test_is_frozen, write_csv,
)


def to_public(row, row_id, split):
    out = {c: row.get(c, "") for c in PUBLIC_COLUMNS}
    out.update({"id": row_id, "split": split, "synthetic": "false"})
    return out


def main(args):
    data_dir = Path(args.data_dir)
    if data_dir.resolve() == DATA.resolve() and test_is_frozen():
        sys.exit(f"The test set is frozen (tag {FROZEN_TAG}); it is never rebuilt.")

    rows = [row for row in read_table(args.sheet) if row.get("keep", "").lower() == "yes"]
    errors = []
    for row in rows:
        where = row.get("key", "?")
        errors += [f"{where}: {e}" for e in label_errors(row)]
        if row.get("source_type") not in EVAL_SOURCES:
            errors.append(f"{where}: source_type {row.get('source_type')!r} cannot be used for evaluation")
        if not row.get("raw_sha256"):
            errors.append(f"{where}: no raw_sha256 (its raw_file was not found)")
        if not row.get("author_group"):
            errors.append(f"{where}: no author_group")
    if errors:
        print(f"{len(errors)} problems in rows with keep=yes; nothing was written:")
        for error in errors:
            print("  " + error)
        sys.exit(1)

    # Calibration complaints were discussed by the annotators, so they never go to test.
    calibration = Path(args.calibration)
    forced = calibration.read_text(encoding="utf-8").split() if calibration.exists() else []
    test, val = split_by_group(rows, args.val_size, SEED, forced_val=forced)
    for prefix, split, part in (("t", "test", test), ("v", "val", val)):
        part = sorted(part, key=lambda row: row["key"])
        random.Random(SEED).shuffle(part)
        public = [to_public(row, f"{prefix}_{i:04d}", split) for i, row in enumerate(part, start=1)]
        write_csv(data_dir / split / f"{split}.csv", public, PUBLIC_COLUMNS)

    languages = ["kk", "ru", "mixed"]
    print(f"{'':6}" + "".join(f"{lang:>7}" for lang in languages) + f"{'total':>7}")
    for split, part in (("test", test), ("val", val)):
        counts = Counter(row["language"] for row in part)
        print(f"{split:6}" + "".join(f"{counts[lang]:>7}" for lang in languages) + f"{len(part):>7}")
    groups = len({row["author_group"] for row in rows})
    print(f"\n{len(rows)} complaints from {groups} author groups -> {data_dir / 'test'}, {data_dir / 'val'}")
    print("Next: python scripts/check_data.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheet", default=str(RAW / "labeling.xlsx"))
    parser.add_argument("--data-dir", default=str(DATA))
    parser.add_argument("--val-size", type=int, default=60)
    parser.add_argument("--calibration", default=str(RAW / "annotation" / "calibration.txt"),
                        help="keys of the calibration complaints, one per line; they go to validation")
    main(parser.parse_args())
