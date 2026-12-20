"""Blind double annotation of the open candidates in the labeling sheet.

Every open candidate (keep still empty) is labeled by at least two people,
independently, each in a file of their own. A file holds only the text and
empty label columns: no language hint, no screening decision, nobody else's
labels. The first CALIBRATION_SIZE complaints are the same in every file and in
the same order. After them the annotators compare labels and talk, so those
complaints are left out of the agreement figures and go to validation. The rest
of each file follows an order of its own.

Then the files are compared. Agreement is Cohen's kappa per field for each pair
of annotators. Every complaint on which they differ goes to an adjudication
sheet, which shows the values given without saying who gave which. Agreed and
adjudicated labels finally go into the labeling sheet.
"""
import random
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

from .data import LABEL_CHOICES, SEED, label_errors, read_table, write_xlsx

CALIBRATION_SIZE = 20
STAGE = "этап"
CALIBRATION, MAIN = "калибровка", "основной"
# Label columns an annotator fills, in the order shown.
LABELS = ["keep", "language", "main_language", "product", "problem_type", "customer_request", "ambiguous"]
COLUMNS = [STAGE, "text", *LABELS, "notes", "key"]
WIDTHS = {STAGE: 11, "text": 80, "keep": 7, "main_language": 9, "ambiguous": 9, "notes": 30, "key": 20}
# Fields whose agreement is reported. ambiguous is the annotator's own doubt, not a label.
AGREEMENT_FIELDS = ["keep", "language", "main_language", "product", "problem_type", "customer_request"]
ALTERNATIVES = " | "
# Files of model annotators start with this. A model's labels can open a dispute,
# but a person settles it: its own doubts do not make a complaint ambiguous, and a
# complaint needs two people's labels to get a gold label.
MODEL_PREFIX = "annotator_claude"


def is_person(name):
    return not name.startswith(MODEL_PREFIX)


# --- files for annotators ----------------------------------------------------

def pick_calibration(rows, n=CALIBRATION_SIZE, seed=SEED):
    """Keys of n calibration complaints, with Kazakh-looking and other texts in
    the proportion they have among all rows (by the language hint)."""
    kazakh = sorted((r for r in rows if r.get("lang_hint") in ("kk?", "mixed?")), key=lambda r: r["key"])
    other = sorted((r for r in rows if r.get("lang_hint") not in ("kk?", "mixed?")), key=lambda r: r["key"])
    n = min(n, len(rows))
    n_kazakh = min(len(kazakh), round(n * len(kazakh) / len(rows))) if rows else 0
    rng = random.Random(seed)
    picked = rng.sample(kazakh, n_kazakh) + rng.sample(other, min(len(other), n - n_kazakh))
    rng.shuffle(picked)
    return [r["key"] for r in picked]


def annotator_rows(rows, calibration, annotator, seed=SEED):
    """The rows of one annotator's file: calibration first, in the given order,
    then everything else in an order of the annotator's own."""
    by_key = {r["key"]: r for r in rows}
    first = [by_key[k] for k in calibration if k in by_key]
    rest = sorted((r for r in rows if r["key"] not in set(calibration)), key=lambda r: r["key"])
    random.Random(seed + annotator).shuffle(rest)
    return ([{STAGE: CALIBRATION, "text": r["text"], "key": r["key"]} for r in first]
            + [{STAGE: MAIN, "text": r["text"], "key": r["key"]} for r in rest])


def rules_lines(markdown):
    """Lines of a short markdown text as (text, bold) pairs for a spreadsheet."""
    lines = []
    for line in markdown.splitlines():
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)  # a link shows as its text
        text = text.replace("**", "").replace("`", "").rstrip()
        bold = text.startswith("#")
        text = text.lstrip("#").strip() if bold else text
        if text.lstrip().startswith("- "):
            text = text.replace("- ", "• ", 1)
        lines.append((text, bold))
    return lines


def write_annotation_file(path, rows, rules=()):
    """An annotator's workbook: the sheet to fill, with dropdowns, and a sheet of rules."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    write_xlsx(path, rows, COLUMNS, choices=LABEL_CHOICES, widths=WIDTHS)
    workbook = load_workbook(path)
    sheet = workbook.active
    sheet.title = "Разметка"
    sheet.column_dimensions[get_column_letter(COLUMNS.index("key") + 1)].hidden = True
    fill = PatternFill("solid", fgColor="FFF2CC")
    for n, row in enumerate(rows, start=2):
        if row[STAGE] == CALIBRATION:
            for cell in sheet[n]:
                cell.fill = fill
    if rules:
        page = workbook.create_sheet("Правила")
        page.column_dimensions["A"].width = 120
        for text, bold in rules:
            page.append([text or None])
            cell = page.cell(page.max_row, 1)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if bold:
                cell.font = Font(bold=True)
    workbook.save(path)


# --- comparing ---------------------------------------------------------------

def read_annotations(paths):
    """{annotator name: {key: row}} for the rows an annotator has labeled (keep set)."""
    out = {}
    for path in paths:
        rows = read_table(path)
        out[Path(path).stem] = {r["key"]: r for r in rows if r.get("key") and r.get("keep") in ("yes", "no")}
    return out


def applies(field, a, b):
    """Whether field is compared for two annotators' rows of one complaint."""
    if field == "keep":
        return True
    if a["keep"] != "yes" or b["keep"] != "yes":
        return False
    if field == "main_language":
        return a.get("language") == "mixed" and b.get("language") == "mixed"
    return True


def cohen_kappa(a, b):
    """Cohen's kappa of two equally long label lists; None when it is undefined
    (no items, or both annotators used one and the same value throughout)."""
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[v] * cb[v] for v in ca) / n ** 2
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def agreement(annotations, keys):
    """Per pair of annotators and per field: (pair, field, n, observed share, kappa),
    over the given complaint keys that both have labeled."""
    out = []
    for (na, ra), (nb, rb) in combinations(sorted(annotations.items()), 2):
        both = [k for k in keys if k in ra and k in rb]
        for field in AGREEMENT_FIELDS:
            pairs = [(ra[k].get(field, ""), rb[k].get(field, "")) for k in both if applies(field, ra[k], rb[k])]
            a, b = [p[0] for p in pairs], [p[1] for p in pairs]
            share = sum(x == y for x, y in pairs) / len(pairs) if pairs else None
            out.append((f"{na}~{nb}", field, len(pairs), share, cohen_kappa(a, b)))
    return out


def _combine(rows):
    """Agreed values of the label fields, alternatives where rows differ, and
    whether anything differs."""
    labels = {}
    keeps = {r["keep"] for r in rows}
    labels["keep"] = keeps.pop() if len(keeps) == 1 else ALTERNATIVES.join(sorted(keeps))
    disputed = ALTERNATIVES in labels["keep"]
    kept = [r for r in rows if r["keep"] == "yes"]
    for field in LABELS[1:-1]:
        if labels["keep"] == "no":
            labels[field] = ""
            continue
        values = {r.get(field, "") for r in kept}
        if field == "main_language":
            values = {r.get(field, "") for r in kept if r.get("language") == "mixed"}
            if not values:
                labels[field] = ""
                continue
        if len(values) == 1:
            labels[field] = values.pop()
        else:
            labels[field] = ALTERNATIVES.join(sorted(v or "(empty)" for v in values))
            disputed = True
    return labels, disputed


def merged(rows, people=None):
    """One complaint's labels from several annotators' rows.

    Returns (labels, disputed): agreed values, alternatives joined by ALTERNATIVES
    where they differ, and whether anything differs. Fields that do not apply
    (labels of a complaint set aside, main_language of a complaint not mixed) are
    empty. people says which rows are a person's (default: all). ambiguous is true
    when a person marked it or the people differ; a model's doubt does not count.
    """
    people = [True] * len(rows) if people is None else people
    labels, disputed = _combine(rows)
    persons = [r for r, p in zip(rows, people) if p]
    people_differ = _combine(persons)[1] if persons else disputed
    any_doubt = any(r.get("ambiguous") == "true" for r in persons if r["keep"] == "yes")
    labels["ambiguous"] = "" if labels["keep"] == "no" else ("true" if any_doubt or people_differ else "false")
    notes = []
    for r in rows:
        if r.get("notes") and r["notes"] not in notes:
            notes.append(r["notes"])
    labels["notes"] = "; ".join(notes)
    return labels, disputed


def _rows_of(annotations, key):
    """One complaint's rows from every annotator who labeled it, and which are people's."""
    names = [n for n in sorted(annotations) if key in annotations[n]]
    return [annotations[n][key] for n in names], [is_person(n) for n in names]


def adjudication_rows(annotations, texts, previous=None):
    """Rows of the adjudication sheet: every complaint labeled by at least two people
    on which the annotators differ. A field in dispute is left empty and its
    alternatives go to the column '<field>?'. Values already filled in an earlier
    version of the sheet (previous: {key: row}) are kept."""
    previous = previous or {}
    keys = sorted({k for a in annotations.values() for k in a})
    out = []
    for key in keys:
        rows, people = _rows_of(annotations, key)
        if sum(people) < 2:
            continue
        labels, disputed = merged(rows, people)
        if not disputed:
            continue
        row = {"text": texts.get(key, ""), "key": key}
        for field in LABELS + ["notes"]:
            value = labels[field]
            if ALTERNATIVES in value:
                row[field + "?"] = value
                value = ""
            row[field] = previous.get(key, {}).get(field) or value
        out.append(row)
    return out


def adjudication_columns():
    columns = ["text"]
    for field in LABELS:
        columns += [field, field + "?"]
    return columns + ["notes", "key"]


def final_labels(annotations, adjudicated):
    """{key: labels} for complaints labeled by at least two people.

    Agreed complaints take the agreed labels; disputed ones take the row of the
    adjudication sheet (adjudicated: {key: row}). Returns (labels, problems):
    a disputed complaint without a complete, valid adjudicated row is a problem.
    """
    out, problems = {}, []
    keys = sorted({k for a in annotations.values() for k in a})
    for key in keys:
        rows, people = _rows_of(annotations, key)
        if sum(people) < 2:
            continue
        labels, disputed = merged(rows, people)
        if disputed:
            if key not in adjudicated:
                problems.append(f"{key}: disputed, but not in the adjudication sheet")
                continue
            labels = {f: adjudicated[key].get(f, "") for f in LABELS + ["notes"]}
        if labels["keep"] not in ("yes", "no"):
            problems.append(f"{key}: keep is {labels['keep']!r}")
            continue
        if labels["keep"] == "no":
            labels.update({f: "" for f in LABELS[1:]})
        else:
            errors = label_errors({**labels, "text": "x"})
            if errors:
                problems.append(f"{key}: " + "; ".join(errors))
                continue
        out[key] = labels
    return out, problems


# --- labels of the model annotator alone ------------------------------------

def clean_notes(notes):
    """notes without the parts that only flag personal data: the text is masked
    by hand before it is published, and notes are published with it."""
    parts = [p.strip() for p in (notes or "").split(";")]
    return "; ".join(p for p in parts if p and "ПДн" not in p)


def model_labels(rows, revisions=()):
    """{key: labels} from the model annotator's rows alone, with revisions applied.

    rows: {key: row} of the model annotator. revisions: dicts with key, field,
    old and new; each says the old value it replaces, so a revision that no
    longer matches the row is a problem instead of a silent change. Labels of a
    complaint set aside are emptied; the model's ambiguous flag is kept.
    Returns (labels, problems), like final_labels.
    """
    out, problems = {}, []
    changed = {}
    for rev in revisions:
        row = rows.get(rev["key"])
        if row is None:
            problems.append(f"{rev['key']}: revision for a complaint the model did not label")
            continue
        current = changed.get((rev["key"], rev["field"]), row.get(rev["field"], ""))
        if current != rev["old"]:
            problems.append(f"{rev['key']}: revision expects {rev['field']}={rev['old']!r}, found {current!r}")
            continue
        changed[(rev["key"], rev["field"])] = rev["new"]
    for key, row in sorted(rows.items()):
        labels = {f: row.get(f, "") for f in LABELS}
        labels.update({f: v for (k, f), v in changed.items() if k == key})
        labels["notes"] = clean_notes(row.get("notes", ""))
        if labels["keep"] not in ("yes", "no"):
            problems.append(f"{key}: keep is {labels['keep']!r}")
            continue
        if labels["keep"] == "no":
            labels.update({f: "" for f in LABELS[1:]})
        else:
            labels["ambiguous"] = labels["ambiguous"] or "false"
            errors = label_errors({**labels, "text": "x"})
            if errors:
                problems.append(f"{key}: " + "; ".join(errors))
                continue
        out[key] = labels
    return out, problems
