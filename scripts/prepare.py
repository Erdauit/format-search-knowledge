"""Turn collected candidates into the labeling sheet data/raw/labeling.xlsx.

Reads every data/raw/inbox*.xlsx and data/raw/inbox*.csv (columns: text,
source_type, source_ref, author, raw_file, collected_at, notes) and updates
the labeling sheet:

- rows already in the sheet are kept exactly as they are, with your labels and edits,
  except origin (where the candidate was found), which follows the latest import;
- new candidates are appended with phone numbers, links, order numbers and similar
  masked by regex, a salted hash of the author, a language hint, and a hash of the
  original (the screenshot in raw_file if given, otherwise the salted text);
- a candidate that nearly repeats an earlier one, and has no keep decision yet,
  gets keep=no and dup_of.

Run it as often as you like. Run without inbox files, it creates an empty
data/raw/inbox_manual.xlsx for complaints you add by hand.

Then, in labeling.xlsx: for each new row, fix personal data the regex missed
(names, addresses), set keep to yes or no, and fill the label columns of kept
rows (docs/labeling_guide.md). Close the file before running this script again.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import (  # noqa: E402
    EVAL_SOURCES, INBOX_COLUMNS, LABEL_CHOICES, LABELING_COLUMNS, RAW, author_group, language_hint,
    load_salt, near_duplicates, read_table, redact, salted_sha256, sha256_file, write_xlsx,
)

CHOICES = LABEL_CHOICES
WIDTHS = {"keep": 7, "text": 70, "notes": 30, "lang_hint": 9, "dup_of": 12, "key": 12, "origin": 24}


def inbox_files(raw):
    return sorted(
        p for p in Path(raw).glob("inbox*")
        if p.suffix.lower() in (".xlsx", ".csv") and not p.name.startswith("~$")
    )


def main(args):
    raw = Path(args.raw)
    paths = inbox_files(raw)
    if not paths:
        template = raw / "inbox_manual.xlsx"
        write_xlsx(template, [], INBOX_COLUMNS, choices={"source_type": sorted(EVAL_SOURCES)},
                   widths={"text": 70, "notes": 30})
        print(f"No inbox files yet. Created {template}: paste complaints there, one per row.")
        return

    salt = load_salt(raw)
    sheet_path = raw / "labeling.xlsx"
    existing = read_table(sheet_path) if sheet_path.exists() else []
    known = {row["key"] for row in existing}
    by_key = {row["key"]: row for row in existing}
    refreshed = set()
    new, repeated, problems = [], 0, []

    for path in paths:
        for line, item in enumerate(read_table(path), start=2):
            text = item.get("text", "")
            if not text.strip():
                continue
            key = "k_" + salted_sha256(text, salt)[:16]
            where = f"{path.name}:{line}"
            origin = where + (f" {item['notes']}" if item.get("notes") else "")
            if key in known:
                repeated += 1
                # origin is written by the scripts, not by people: it follows the latest import.
                if key in by_key and key not in refreshed:
                    by_key[key]["origin"] = origin
                    refreshed.add(key)
                continue
            known.add(key)

            raw_file = item.get("raw_file", "")
            if raw_file:
                file = Path(raw_file) if Path(raw_file).is_absolute() else raw / raw_file
                if file.exists():
                    raw_hash = sha256_file(file)
                else:
                    raw_hash = ""
                    problems.append(f"{where}: raw_file {raw_file} not found")
            else:
                raw_hash = salted_sha256(text, salt)

            author = item.get("author", "")
            if not author:
                problems.append(f"{where}: no author, so this complaint is a group of its own")
            source_type = item.get("source_type", "")
            if source_type not in EVAL_SOURCES:
                problems.append(f"{where}: source_type {source_type!r} is not one of {sorted(EVAL_SOURCES)}")

            masked, found = redact(text)
            new.append({
                "text": masked,
                "lang_hint": language_hint(text),
                "pii_found": " ".join(found),
                "source_type": source_type,
                "source_ref": item.get("source_ref", ""),
                "collected_at": item.get("collected_at", ""),
                "author_group": author_group(author or key, salt),
                "raw_sha256": raw_hash,
                "origin": origin,
                "key": key,
            })

    rows = existing + new
    duplicates = 0
    for i, j, _ in near_duplicates([row["text"] for row in rows]):
        # Only rows nobody has decided on yet: new ones and those with keep empty.
        if not rows[j].get("keep") and not rows[j].get("dup_of"):
            rows[j]["dup_of"] = rows[i]["key"]
            rows[j]["keep"] = "no"
            duplicates += 1

    if sheet_path.exists():
        shutil.copy2(sheet_path, raw / "labeling.backup.xlsx")
    try:
        # Rows set aside (keep=no) stay in the file, so a later import does not bring them back.
        write_xlsx(sheet_path, rows, LABELING_COLUMNS, choices=CHOICES, widths=WIDTHS,
                   hide=lambda row: row.get("keep") == "no")
    except PermissionError:
        sys.exit(f"Cannot write {sheet_path}: close it in Excel and run again.")

    masked_rows = sum(1 for row in new if row["pii_found"])
    print(f"Inbox files: {', '.join(p.name for p in paths)}")
    print(f"New candidates: {len(new)} (exact repeats of earlier candidates, skipped: {repeated})")
    print(f"  marked as near duplicates (keep=no): {duplicates}")
    print(f"  with personal data masked by regex: {masked_rows}")
    print(f"Labeling sheet: {sheet_path} ({len(rows)} rows)")
    if problems:
        print(f"\n{len(problems)} problems:")
        for problem in problems:
            print("  " + problem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default=str(RAW), help="folder with inbox files and the labeling sheet")
    main(parser.parse_args())
