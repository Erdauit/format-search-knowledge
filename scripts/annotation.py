"""Blind double annotation of the open candidates in data/raw/labeling.xlsx.

  python scripts/annotation.py make        files for annotators 1 and 2
  python scripts/annotation.py make 3      one more annotator, with an order of their own
  python scripts/annotation.py agree       agreement so far, and the adjudication sheet
  python scripts/annotation.py apply       agreed and adjudicated labels into labeling.xlsx

make writes data/raw/annotation/annotator_N.xlsx: every candidate whose keep is
still empty, with the text and empty label columns only, and a sheet of rules
(docs/labeling_rules_ru.md). The first 20 complaints are the calibration set,
the same in every file; their keys are kept in calibration.txt, and split.py
sends them to validation. An existing file is never overwritten without --force.

agree reads every annotator_*.xlsx in that folder, prints Cohen's kappa per field
for each pair of annotators, separately for the calibration set and the rest,
and writes adjudication.xlsx: the complaints on which annotators differ. A field
in dispute is empty, and the values given are in the column next to it, without
saying who gave which. Fill the empty fields there. Running agree again keeps
what you have filled.

apply writes the labels into labeling.xlsx, for complaints labeled by at least
two people whose keep is still empty there. apply --model takes instead the
model annotator's labels alone (annotator_claude.xlsx), with the changes listed
in revisions.csv (key, field, old, new, reason) applied on top: the labels used
when no second person labeled the set (HYPOTHESES.md, section 8). It writes nothing while a
disputed complaint is not settled or a label is invalid. A model annotator
(annotator_claude*.xlsx) can open a dispute, but it is not one of the two people,
and its doubts do not make a complaint ambiguous.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.annotation import (  # noqa: E402
    CALIBRATION_SIZE, MODEL_PREFIX, LABELS, WIDTHS, adjudication_columns, adjudication_rows, agreement,
    annotator_rows, final_labels, model_labels, pick_calibration, read_annotations, rules_lines,
    write_annotation_file,
)
from fsk.data import LABEL_CHOICES, LABELING_COLUMNS, RAW, ROOT, read_table, write_xlsx  # noqa: E402

RULES = ROOT / "docs" / "labeling_rules_ru.md"


def annotator_files(folder):
    return sorted(p for p in Path(folder).glob("annotator_*.xlsx") if not p.name.startswith("~$"))


def read_calibration(folder):
    path = Path(folder) / "calibration.txt"
    return path.read_text(encoding="utf-8").split() if path.exists() else []


def make(args):
    folder = Path(args.folder)
    rows = [r for r in read_table(args.sheet) if not r.get("keep")]
    calibration = read_calibration(folder)
    if not calibration:
        calibration = pick_calibration(rows, CALIBRATION_SIZE)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "calibration.txt").write_text("\n".join(calibration) + "\n", encoding="utf-8")
    rules = rules_lines(RULES.read_text(encoding="utf-8"))
    for n in args.annotators:
        path = folder / f"annotator_{n}.xlsx"
        if path.exists() and not args.force:
            print(f"{path} exists, left as it is (--force overwrites it, with its labels)")
            continue
        out = annotator_rows(rows, calibration, n)
        write_annotation_file(path, out, rules)
        print(f"{path}: {len(out)} complaints, the first {sum(k in calibration for k in (r['key'] for r in out))} "
              f"for calibration")


def fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def agree(args):
    folder = Path(args.folder)
    paths = annotator_files(folder)
    if len(paths) < 2:
        sys.exit(f"Need at least two annotator files in {folder}, found {len(paths)}.")
    annotations = read_annotations(paths)
    calibration = set(read_calibration(folder))
    for name, labeled in annotations.items():
        print(f"{name}: {len(labeled)} complaints labeled")
    every = {k for a in annotations.values() for k in a}
    for title, keys in (("calibration", sorted(every & calibration)), ("main", sorted(every - calibration))):
        print(f"\n{title + ':':<13}{'pair':<26}{'field':<18}{'n':>5}{'agree':>8}{'kappa':>8}")
        for pair, field, n, share, kappa in agreement(annotations, keys):
            print(f"{'':13}{pair:<26}{field:<18}{n:>5}{fmt(share):>8}{fmt(kappa):>8}")

    sheet = folder / "adjudication.xlsx"
    previous = {r["key"]: r for r in read_table(sheet)} if sheet.exists() else {}
    texts = {r["key"]: r["text"] for r in read_table(args.sheet)}
    rows = adjudication_rows(annotations, texts, previous)
    widths = {**WIDTHS, "text": 60}
    widths.update({f + "?": 14 for f in LABELS})
    try:
        write_xlsx(sheet, rows, adjudication_columns(), choices=LABEL_CHOICES, widths=widths)
    except PermissionError:
        sys.exit(f"Cannot write {sheet}: close it in Excel and run again.")
    print(f"\n{len(rows)} complaints in dispute -> {sheet}")


def apply(args):
    folder = Path(args.folder)
    if args.model:
        path = folder / f"{MODEL_PREFIX}.xlsx"
        rows = read_annotations([path])[path.stem]
        revisions_path = folder / "revisions.csv"
        revisions = read_table(revisions_path) if revisions_path.exists() else []
        labels, problems = model_labels(rows, revisions)
        print(f"{len(rows)} complaints labeled by the model, {len(revisions)} revisions")
    else:
        annotations = read_annotations(annotator_files(folder))
        sheet = folder / "adjudication.xlsx"
        adjudicated = {r["key"]: r for r in read_table(sheet)} if sheet.exists() else {}
        labels, problems = final_labels(annotations, adjudicated)
    if problems:
        print(f"{len(problems)} problems; nothing was written:")
        for problem in problems:
            print("  " + problem)
        sys.exit(1)
    rows = read_table(args.sheet)
    written = kept = 0
    for row in rows:
        if not row.get("keep") and row["key"] in labels:
            row.update(labels[row["key"]])
            written += 1
            kept += row["keep"] == "yes"
    shutil.copy2(args.sheet, Path(args.sheet).with_name("labeling.backup.xlsx"))
    from prepare import CHOICES, WIDTHS as SHEET_WIDTHS
    try:
        write_xlsx(args.sheet, rows, LABELING_COLUMNS, choices=CHOICES, widths=SHEET_WIDTHS,
                   hide=lambda row: row.get("keep") == "no")
    except PermissionError:
        sys.exit(f"Cannot write {args.sheet}: close it in Excel and run again.")
    print(f"{written} complaints labeled in {args.sheet} ({kept} kept). Next: python scripts/split.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheet", default=str(RAW / "labeling.xlsx"))
    parser.add_argument("--folder", default=str(RAW / "annotation"))
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("make")
    p.add_argument("annotators", nargs="*", type=int, default=[1, 2])
    p.add_argument("--force", action="store_true")
    commands.add_parser("agree")
    p = commands.add_parser("apply")
    p.add_argument("--model", action="store_true",
                   help="the model annotator's labels alone, with revisions.csv applied")
    args = parser.parse_args()
    {"make": make, "agree": agree, "apply": apply}[args.command](args)
