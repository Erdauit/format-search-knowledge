"""Parse a model output and score it against gold labels.

The same rules apply to every setup (few-shot, LoRA, QLoRA) and every decoder:
1. The first JSON object in the output is the answer. If it does not parse,
   is not an object, or lacks one of the four keys, the output is invalid
   and scores 0 on every field.
2. Each value is lowercased and stripped; runs of spaces or hyphens become "_".
   A value that is not a string becomes None.
3. A value outside the closed list is simply wrong. There is no synonym mapping.
4. The text after the JSON object is the reply. It is not part of exact match.
"""
import json
import re

from .schema import ALLOWED, FIELDS, NOT_STATED

_DECODER = json.JSONDecoder()


def normalize(value):
    if not isinstance(value, str):
        return None
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def parse_output(text):
    """Split a raw model output into (answer, reply).

    answer is a dict of normalized values, or None if the output is invalid.
    reply is the text after the first JSON object, or the whole text if no
    object could be read.
    """
    start = text.find("{")
    if start == -1:
        return None, text.strip()
    try:
        obj, end = _DECODER.raw_decode(text, start)
    except json.JSONDecodeError:
        return None, text.strip()
    reply = text[end:].strip()
    if not isinstance(obj, dict) or any(k not in obj for k in FIELDS):
        return None, reply
    return {k: normalize(obj[k]) for k in FIELDS}, reply


def field_hits(answer, gold):
    """1 or 0 for every field. An invalid answer (None) misses every field."""
    if answer is None:
        return {k: 0 for k in FIELDS}
    return {k: int(answer[k] == gold[k]) for k in FIELDS}


def score(answer, gold):
    """Per-example score s_i: the mean of the four field hits."""
    hits = field_hits(answer, gold)
    return sum(hits.values()) / len(FIELDS)


def in_schema(answer):
    """True if the answer is valid and every value is in its closed list."""
    return answer is not None and all(answer[k] in ALLOWED[k] for k in FIELDS)


def field_hallucinations(answer, gold):
    """Fields where the complaint states nothing but the model asserts a value.

    Only fields with a "not stated" value count (product=unknown,
    customer_request=none). An invalid answer, or a non-string value such
    as null, asserts nothing.
    """
    if answer is None:
        return []
    return [
        k for k, empty in NOT_STATED.items()
        if gold[k] == empty and answer[k] is not None and answer[k] != empty
    ]
