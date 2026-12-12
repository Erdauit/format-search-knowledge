"""Closed label lists and the 819 valid answers.

schema/labels.json is the single source of truth for the allowed values.
"""
import itertools
import json
from pathlib import Path

LABELS_PATH = Path(__file__).resolve().parent.parent / "schema" / "labels.json"

with open(LABELS_PATH, encoding="utf-8") as _f:
    _SPEC = json.load(_f)

FIELDS = _SPEC["field_order"]      # order of keys in every answer
ALLOWED = _SPEC["fields"]          # field -> list of allowed values
NOT_STATED = _SPEC["not_stated"]   # field -> value meaning "the complaint does not say"


def canonical(answer):
    """The exact JSON line a model is trained to produce for an answer."""
    return json.dumps({k: answer[k] for k in FIELDS}, ensure_ascii=False)


def all_answers():
    """Every valid answer as a dict, in a fixed order: 13 * 3 * 7 * 3 = 819."""
    value_lists = [ALLOWED[k] for k in FIELDS]
    return [dict(zip(FIELDS, values)) for values in itertools.product(*value_lists)]


def check_gold(gold):
    """Raise ValueError if a gold label is missing or outside the closed lists."""
    for k in FIELDS:
        if gold.get(k) not in ALLOWED[k]:
            raise ValueError(f"gold {k}={gold.get(k)!r} is not in the allowed list")
