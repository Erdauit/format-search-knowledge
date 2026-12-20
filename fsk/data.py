"""Helpers for collecting, preparing, checking and splitting real complaints.

Raw text may contain personal data. Everything derived from raw text stays in
data/raw/ (git-ignored) until it has been redacted and checked by hand.
"""
import csv
import datetime
import hashlib
import random
import re
import secrets
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .schema import ALLOWED, FIELDS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"

# Seed for splitting and shuffling the evaluation sets.
SEED = 20261212
# The test set never has fewer complaints than this; validation gets the rest, up to VAL_MAX.
MIN_TEST = 150
VAL_MAX = 60

# Columns of a collection file data/raw/inbox*.xlsx (or .csv): one complaint per row.
INBOX_COLUMNS = ["text", "source_type", "source_ref", "author", "raw_file", "collected_at", "notes"]

# Columns of the labeling sheet data/raw/labeling.xlsx, in the order they are shown.
LABELING_COLUMNS = [
    "keep", "text", "lang_hint", "language", "main_language", "product", "problem_type",
    "customer_request", "ambiguous", "notes", "pii_found", "dup_of", "source_type",
    "source_ref", "collected_at", "author_group", "raw_sha256", "origin", "key",
]

# Allowed values of the label columns, shown as dropdowns in every sheet people fill in.
LABEL_CHOICES = {k: ALLOWED[k] for k in FIELDS}
LABEL_CHOICES.update({"keep": ["yes", "no"], "main_language": ["kk", "ru"], "ambiguous": ["true", "false"]})

# Columns of the evaluation and training data files.
PUBLIC_COLUMNS = [
    "id", "text", "split", "source_type", "source_ref", "collected_at", "author_group", "language",
    "main_language", "product", "problem_type", "customer_request", "ambiguous", "synthetic",
    "raw_sha256", "notes",
]
TRAIN_EXTRA_COLUMNS = ["generator", "prompt_version", "reference_reply"]

# Source types allowed in test and validation (see docs/data_sources.md):
# forwarded: a message to a seller or support, sent to us by its author;
# post: a public post addressed to a company, e.g. on Threads;
# comment: a public comment under a company's post; telegram: a public Telegram chat.
EVAL_SOURCES = {"forwarded", "post", "comment", "telegram"}

# Two texts count as near duplicates when their character 5-gram sets have a
# Jaccard similarity of at least NEAR_DUP, or when at least CONTAIN of the smaller
# set lies in the larger one (an edited repost, a quoted complaint). Containment
# is used only for texts with at least MIN_CONTAIN 5-grams: a two-word text is
# contained in many others.
NEAR_DUP = 0.7
CONTAIN = 0.9
MIN_CONTAIN = 20


# --- files -------------------------------------------------------------------

def cell_text(value):
    """A spreadsheet cell as a string: empty for None, dates as YYYY-MM-DD."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime.datetime):
        return value.date().isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def read_csv(path):
    """Read a CSV written by us, Excel (comma or semicolon) or Google Sheets."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        delimiter = ";" if header.count(";") > header.count(",") else ","
        f.seek(0)  # the utf-8-sig decoder skips a BOM again after seeking to 0
        return list(csv.DictReader(f, delimiter=delimiter))


def write_csv(path, rows, columns):
    """Write a public data file: UTF-8 without BOM, comma-separated, LF line ends."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    """Rows of a .xlsx or .csv file, as dicts of strings. Empty rows are skipped."""
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        return read_csv(path)
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    lines = workbook.active.iter_rows(values_only=True)
    header = [cell_text(v) for v in next(lines, ())]
    rows = []
    for values in lines:
        row = {h: cell_text(v) for h, v in zip(header, values) if h}
        if any(row.values()):
            rows.append(row)
    workbook.close()
    return rows


def write_xlsx(path, rows, columns, choices=None, widths=None, hide=None):
    """Write a work sheet for Excel or Google Sheets.

    choices maps a column to its allowed values, shown as a dropdown that
    rejects anything else. widths maps a column to its width in characters.
    hide(row) -> True hides that row; the row stays in the file and is read back.
    """
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    workbook = Workbook()
    sheet = workbook.active
    sheet.append(columns)
    for row in rows:
        values = []
        for c in columns:
            value = ILLEGAL_CHARACTERS_RE.sub("", str(row.get(c, "") or ""))
            values.append(value if value else None)
        sheet.append(values)
    for line in sheet.iter_rows(min_row=2):
        for cell in line:
            if cell.data_type == "f":
                cell.data_type = "s"  # a text starting with "=" stays text
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    if hide:
        for n, row in enumerate(rows, start=2):
            if hide(row):
                sheet.row_dimensions[n].hidden = True
    last_row = max(len(rows) + 1, 2) + 1000
    for i, c in enumerate(columns, start=1):
        letter = get_column_letter(i)
        sheet.column_dimensions[letter].width = (widths or {}).get(c, 14)
        if choices and c in choices:
            rule = DataValidation(type="list", formula1='"' + ",".join(choices[c]) + '"', allow_blank=True)
            rule.error = "Choose a value from the list."
            rule.showErrorMessage = True
            sheet.add_data_validation(rule)
            rule.add(f"{letter}2:{letter}{last_row}")
    sheet.freeze_panes = "C2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{len(rows) + 1}"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


# --- hashing -----------------------------------------------------------------

def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_salt(raw_dir=RAW):
    """A secret random salt, created once and kept only in raw_dir."""
    path = Path(raw_dir) / "salt.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(16), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip()


def salted_sha256(text, salt):
    """Hash of an original text. The salt matters: the public redacted text plus
    an unsalted hash would let anyone recover a masked phone number by trying
    all of them."""
    return sha256_text(salt + "|" + text)


def author_group(author, salt):
    """Salted hash of an author. Stable across runs, but without the salt it
    cannot be reversed by trying known names or nicknames."""
    return "g_" + sha256_text(salt + "|" + author.strip().lower())[:12]


# --- personal data -----------------------------------------------------------

PII_PATTERNS = [
    ("[URL]", re.compile(r"https?://\S+|www\.\S+|\bt\.me/\S+", re.IGNORECASE)),
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("[CARD]", re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")),
    ("[PHONE]", re.compile(r"(?:\+7|\b8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}\b")),
    ("[ORDER_ID]", re.compile(r"\b[A-Z]{2}\d{9}[A-Z]{2}\b|\b\d{6,}\b")),
]
MENTION = re.compile(r"(?<![\w@])@\w[\w.]*\w")

# @handles of companies stay in the text: who a complaint is addressed to is not
# personal data. A handle is kept if it contains one of these names.
BRANDS = [
    "qazpost", "kazpost", "kaspi", "wildberries", "ozon", "arbuz", "halyk", "temu",
    "pinduoduo", "aliexpress", "cdek", "kimigo", "janapost", "technodom", "sulpak", "mechta",
    "alser", "lamoda", "airba", "magnum", "glovo", "wolt", "yandex", "tezber", "revel",
    "forte", "bankffin", "auspost",
]


def redact(text):
    """Replace links, emails, card numbers, phone numbers, order and tracking
    numbers and personal @mentions with placeholders. Returns (text, placeholders used).

    @handles of the companies in BRANDS are kept. Names and addresses written as
    plain words are NOT found: every text is still checked by hand.
    """
    found = []
    for placeholder, pattern in PII_PATTERNS:
        text, count = pattern.subn(placeholder, text)
        if count:
            found.append(placeholder)

    def mask(match):
        handle = match.group(0).lower()
        if any(brand in handle for brand in BRANDS):
            return match.group(0)
        if "[NAME]" not in found:
            found.append("[NAME]")
        return "[NAME]"

    return MENTION.sub(mask, text), found


# --- language hint -----------------------------------------------------------

KK_LETTERS = set("әғқңөұүһі")
RU_MARKERS = {
    "и", "что", "это", "уже", "где", "когда", "мне", "меня", "мой", "моя",
    "пожалуйста", "заказ", "вообще", "короче", "почему", "нет", "как", "вы", "вам",
    "верните", "деньги", "был", "была", "было", "до", "сих", "пор",
}


def has_kazakh_letters(text):
    return any(ch in KK_LETTERS for ch in text.lower())


def language_hint(text):
    """A rough first guess to speed up labeling, never a label.

    No Kazakh-specific letters: probably ru. Kazakh letters and at least two
    common Russian words: probably mixed. Otherwise: probably kk. Kazakh typed
    without its own letters (к for қ, о for ө) is hinted as ru.
    """
    if not has_kazakh_letters(text):
        return "ru?"
    words = re.findall(r"[^\W\d_]+", text.lower())
    ru_hits = sum(word in RU_MARKERS for word in words)
    return "mixed?" if ru_hits >= 2 else "kk?"


# --- duplicates --------------------------------------------------------------

def shingles(text, n=5):
    """Set of character n-grams of the text, ignoring case, punctuation and spacing."""
    t = re.sub(r"[^\w\s]", "", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0


def similarity(a, b):
    """Near-duplicate score of two shingle sets: the larger of their Jaccard
    similarity rescaled so that NEAR_DUP maps to 1, and their containment
    rescaled so that CONTAIN maps to 1 (when both sets are long enough).
    A score of at least 1 means near duplicates."""
    if not a or not b:
        return 0.0
    common = len(a & b)
    score = common / len(a | b) / NEAR_DUP
    if min(len(a), len(b)) >= MIN_CONTAIN:
        score = max(score, common / min(len(a), len(b)) / CONTAIN)
    return score


def near_duplicates(texts_a, texts_b=None):
    """Pairs (i, j, score) of near duplicates (score >= 1, see similarity), sorted.

    With one list: pairs inside it, i < j. With two lists: i indexes texts_a
    and j indexes texts_b.
    """
    sa = [shingles(t) for t in texts_a]
    sb = sa if texts_b is None else [shingles(t) for t in texts_b]
    pairs = []
    for i, x in enumerate(sa):
        for j in range(i + 1 if texts_b is None else 0, len(sb)):
            score = similarity(x, sb[j])
            if score >= 1:
                pairs.append((i, j, score))
    return pairs


# --- labels and splitting ----------------------------------------------------

def label_errors(row):
    """Problems with the labels of one complaint. An empty list means valid."""
    errors = []
    for k in FIELDS:
        if row.get(k, "") not in ALLOWED[k]:
            errors.append(f"{k}={row.get(k, '')!r} is not an allowed value")
    language, main = row.get("language", ""), row.get("main_language", "")
    if language == "mixed" and main not in ("kk", "ru"):
        errors.append("a mixed complaint needs main_language kk or ru")
    if language in ("kk", "ru") and main:
        errors.append("main_language is only for mixed complaints")
    if row.get("ambiguous", "") not in ("true", "false"):
        errors.append("ambiguous must be true or false")
    if not row.get("text", "").strip():
        errors.append("empty text")
    return errors


def split_by_group(rows, val_size, seed=SEED, forced_val=()):
    """Split rows into (test, val) so that no author_group is in both.

    Groups are visited in a seeded random order. A group goes to validation if
    that keeps every language under its validation target, where the targets
    give validation about val_size rows with the same language mix as all rows.
    Every other group goes to test.

    forced_val holds keys of rows that must not be in test (the calibration
    complaints, whose labels were discussed by the annotators): their groups go
    to validation first and count towards its targets.
    """
    if not rows:
        return [], []
    groups = defaultdict(list)
    for row in rows:
        groups[row["author_group"]].append(row)
    totals = Counter(row["language"] for row in rows)
    target = {lang: round(val_size * n / len(rows)) for lang, n in totals.items()}
    forced = {row["author_group"] for row in rows if row.get("key") in set(forced_val)}
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order = [g for g in order if g in forced] + [g for g in order if g not in forced]
    in_val = Counter()
    test, val = [], []
    for g in order:
        need = Counter(row["language"] for row in groups[g])
        if g in forced or all(in_val[lang] + n <= target[lang] for lang, n in need.items()):
            val.extend(groups[g])
            in_val.update(need)
        else:
            test.extend(groups[g])
    return test, val


# --- git ---------------------------------------------------------------------

FROZEN_TAG = "test-frozen"



def split_keeping_test(rows, seed=SEED, forced_val=(), min_test=MIN_TEST, val_max=VAL_MAX):
    """split_by_group with the validation size chosen so that test keeps at least
    min_test rows: validation aims at min(val_max, n - min_test) rows and shrinks
    until the test set is large enough. Returns (test, val, target), or a test set
    below min_test when even the forced rows leave too few."""
    target = max(0, min(val_max, len(rows) - min_test))
    for size in range(target, -1, -1):
        test, val = split_by_group(rows, size, seed, forced_val=forced_val)
        if len(test) >= min_test:
            return test, val, size
    return test, val, 0

def git(*args):
    """Output of a git command run in the repository, or None if it fails."""
    try:
        result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def test_is_frozen():
    return bool(git("tag", "--list", FROZEN_TAG))
