"""Check the data files before they are committed and before training.

Checks data/test/test.csv, data/val/val.csv and data/train/train.csv (those that
exist): columns, ids, labels, sources, personal data left in the text, language
labels against the letters used, duplicates inside and across sets, authors shared
between sets, the size of the test set, and, once the tag test-frozen exists,
that the test file is unchanged since then.

Errors make the exit code 1. Warnings are for a human to look at. With --report,
the output is also written to a file, e.g. runs/data_check.txt for the repository.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import (  # noqa: E402
    CONTAIN, DATA, EVAL_SOURCES, FROZEN_TAG, MIN_CONTAIN, NEAR_DUP, PUBLIC_COLUMNS, TRAIN_EXTRA_COLUMNS, git,
    has_kazakh_letters, label_errors, near_duplicates, read_csv, redact, test_is_frozen,
)
from fsk.schema import FIELDS  # noqa: E402

MIN_TEST = 150
SPLITS = {"test": "t", "val": "v", "train": "tr"}
ID_DIGITS = {"test": 4, "val": 4, "train": 5}


def check_split(name, rows, errors, warnings):
    prefix = SPLITS[name]
    required = PUBLIC_COLUMNS + (TRAIN_EXTRA_COLUMNS if name == "train" else [])
    columns = list(rows[0].keys()) if rows else []
    missing = [c for c in required if c not in columns]
    if missing:
        errors.append(f"{name}: missing columns {missing}")
        return
    id_pattern = re.compile(rf"^{prefix}_\d{{{ID_DIGITS[name]}}}$")
    for row_id, n in Counter(row["id"] for row in rows).items():
        if n > 1:
            errors.append(f"{name}: id {row_id} appears {n} times")
    for row in rows:
        where = f"{name} {row['id']}"
        if not id_pattern.match(row["id"]):
            errors.append(f"{where}: id does not look like {prefix}_{'0' * ID_DIGITS[name]}")
        if row["split"] != name:
            errors.append(f"{where}: split is {row['split']!r}")
        errors.extend(f"{where}: {e}" for e in label_errors(row))
        if name != "train":
            if row["synthetic"] != "false":
                errors.append(f"{where}: synthetic must be false")
            if row["source_type"] not in EVAL_SOURCES:
                errors.append(f"{where}: source_type {row['source_type']!r} cannot be used for evaluation")
            if not re.fullmatch(r"[0-9a-f]{64}", row["raw_sha256"]):
                errors.append(f"{where}: raw_sha256 is not a SHA-256 hash")
            masked, found = redact(row["text"])
            if found:
                warnings.append(f"{where}: possible personal data {found}: {row['text'][:80]!r}")
        if row["language"] == "ru" and has_kazakh_letters(row["text"]):
            warnings.append(f"{where}: labeled ru but has Kazakh letters")
        if row["language"] == "kk" and not has_kazakh_letters(row["text"]):
            warnings.append(f"{where}: labeled kk but has no Kazakh letters (Kazakh typed with Russian letters?)")
    for i, j, score in near_duplicates([row["text"] for row in rows]):
        message = f"{name}: {rows[i]['id']} and {rows[j]['id']} are near duplicates (score {score:.2f})"
        (warnings if name == "train" else errors).append(message)


def check_across(sets, errors):
    names = list(sets)
    for a_index, a in enumerate(names):
        for b in names[a_index + 1:]:
            shared = {r["author_group"] for r in sets[a]} & {r["author_group"] for r in sets[b]}
            if shared:
                errors.append(f"{a} and {b} share {len(shared)} author groups, e.g. {sorted(shared)[0]}")
            hashes = {r["raw_sha256"] for r in sets[a]} & {r["raw_sha256"] for r in sets[b]}
            if hashes:
                errors.append(f"{a} and {b} share {len(hashes)} originals (raw_sha256)")
            pairs = near_duplicates([r["text"] for r in sets[a]], [r["text"] for r in sets[b]])
            for i, j, score in pairs:
                errors.append(f"{sets[a][i]['id']} ({a}) and {sets[b][j]['id']} ({b}) are near duplicates (score {score:.2f})")


def check_frozen(errors):
    path = "data/test/test.csv"
    if git("diff", "--quiet", FROZEN_TAG, "--", path) is None:
        errors.append(f"{path} differs from the version tagged {FROZEN_TAG}")
    commits = (git("log", "--format=%H", "--", path) or "").split()
    if len(commits) != 1:
        errors.append(f"{path} must have exactly one commit, it has {len(commits)}")


def summary(sets):
    lines = []
    languages = ["kk", "ru", "mixed"]
    lines.append(f"{'':7}" + "".join(f"{lang:>7}" for lang in languages) + f"{'total':>7}{'ambig.':>8}")
    for name, rows in sets.items():
        counts = Counter(row["language"] for row in rows)
        ambiguous = sum(row["ambiguous"] == "true" for row in rows)
        lines.append(f"{name:7}" + "".join(f"{counts[lang]:>7}" for lang in languages) + f"{len(rows):>7}{ambiguous:>8}")
    for field in FIELDS[:3]:
        lines.append(f"\n{field}:")
        for name, rows in sets.items():
            counts = Counter(row[field] for row in rows)
            lines.append(f"  {name:6} " + ", ".join(f"{value} {n}" for value, n in counts.most_common()))
    return lines


def main(args):
    data_dir = Path(args.data_dir)
    errors, warnings = [], []
    sets = {}
    for name in SPLITS:
        path = data_dir / name / f"{name}.csv"
        if path.exists():
            sets[name] = read_csv(path)
            check_split(name, sets[name], errors, warnings)
    if not sets:
        sys.exit(f"No data files under {data_dir}.")
    check_across(sets, errors)

    test = sets.get("test", [])
    if "test" in sets:
        languages = Counter(row["language"] for row in test)
        if len(test) < MIN_TEST:
            errors.append(f"test has {len(test)} complaints, at least {MIN_TEST} are required")
        for lang in ("kk", "ru"):
            if not languages[lang]:
                errors.append(f"test has no {lang} complaints")
    if data_dir.resolve() == DATA.resolve() and test_is_frozen():
        check_frozen(errors)

    lines = summary(sets)
    lines.append(
        f"\nNear duplicates: Jaccard similarity of character 5-grams >= {NEAR_DUP}, or at least "
        f"{CONTAIN:.0%} of the shorter text's 5-grams in the longer one (texts of >= {MIN_CONTAIN} 5-grams)."
    )
    lines.append(f"Frozen ({FROZEN_TAG} tag): {'yes' if test_is_frozen() else 'no'}")
    lines.append(f"\n{len(errors)} errors")
    lines += ["  " + e for e in errors]
    lines.append(f"{len(warnings)} warnings")
    lines += ["  " + w for w in warnings]
    report = "\n".join(lines)
    print(report)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report + "\n", encoding="utf-8")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(DATA))
    parser.add_argument("--report", help="also write the output to this file")
    main(parser.parse_args())
