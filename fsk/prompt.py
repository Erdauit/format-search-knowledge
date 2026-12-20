"""The one instruction every setup shares, the chat messages, and few-shot exemplars.

A model's answer is the canonical JSON line of fsk.schema, a blank line, and a
reply to the customer. Few-shot puts k solved examples between the instruction
and the complaint as earlier chat turns; LoRA and QLoRA get the same messages
without them. So the prompts of the setups differ only by the exemplar block.
"""
import random

from .schema import ALLOWED, FIELDS, canonical

INSTRUCTION_VERSION = "v1"
ANSWER_SEP = "\n\n"  # between the JSON line and the reply

_MEANING = {
    "product": {
        "electronics": "phones, laptops, TVs, headphones, chargers",
        "home_appliances": "kettles, blenders, vacuum cleaners, washing machines",
        "clothing": "clothes",
        "shoes": "shoes, sneakers, boots",
        "cosmetics": "cosmetics, perfume, skin care",
        "food": "groceries, drinks, restaurant orders",
        "home_furniture": "furniture, dishes, textiles, decor",
        "kids_toys": "toys and children's goods",
        "books_stationery": "books, notebooks, stationery",
        "sports": "sports goods",
        "auto": "car parts and accessories",
        "other": "goods that are named but fit none of the above",
        "unknown": "the goods are not named (\"посылка\", \"заказ\", \"тапсырыс\")",
    },
    "problem_type": {
        "damaged": "arrived broken, spoiled or not working",
        "wrong_item": "another item, wrong size, colour or model, or something missing",
        "late": "arrived late or never arrived",
    },
    "customer_request": {
        "refund": "money back",
        "replacement": "exchange for the right or an intact item",
        "compensation": "partial refund, discount, bonuses",
        "status_update": "where the order is or when it will arrive",
        "cancel_order": "cancel the order before delivery",
        "none": "no explicit request",
        "other": "an explicit request that fits none of the above",
    },
    "language": {
        "kk": "Kazakh",
        "ru": "Russian",
        "mixed": "both: the second language gives a whole phrase or at least two words",
    },
}
assert all(set(_MEANING[f]) == set(ALLOWED[f]) for f in FIELDS), "instruction and schema disagree"


def _field_lines():
    lines = []
    for field in FIELDS:
        lines.append(f"{field}:")
        lines += [f"- {value}: {_MEANING[field][value]}" for value in ALLOWED[field]]
    return "\n".join(lines)


INSTRUCTION = f"""You handle customer complaints about online orders in Kazakhstan. A complaint is written in Kazakh, Russian, or a mix of both.

Answer in exactly this format:
1. One line with a JSON object with the keys {", ".join(FIELDS)}, in this order. Each value is one item from its list below.
2. An empty line.
3. A short, polite reply to the customer in the main language of the complaint (Kazakh or Russian). Do not promise anything specific and do not invent facts.

{_field_lines()}

Rules:
- If several problems apply, damaged comes before wrong_item, and wrong_item before late.
- Only a request the customer states counts. If there are several, take the first one.
- Use only what the complaint says."""


def target(row):
    """The answer a model is trained to produce for a labeled row."""
    return canonical({k: row[k] for k in FIELDS}) + ANSWER_SEP + row["reference_reply"].strip()


def messages(text, exemplars=(), instruction=INSTRUCTION):
    """Chat messages for one complaint; exemplars are labeled rows with a reference_reply.
    Every run uses INSTRUCTION; another instruction is only for live changes in the demo."""
    out = [{"role": "system", "content": instruction}]
    for ex in exemplars:
        out += [{"role": "user", "content": ex["text"]}, {"role": "assistant", "content": target(ex)}]
    out.append({"role": "user", "content": text})
    return out


def prompt_ids(tokenizer, text, exemplars=(), instruction=INSTRUCTION):
    """Token ids of the prompt, ending where the model starts its answer."""
    return tokenizer.apply_chat_template(messages(text, exemplars, instruction), add_generation_prompt=True,
                                         tokenize=True, return_dict=False)


def sample_exemplars(pool, k, seed):
    """k exemplars from the training pool with at least one kk, one ru and one mixed
    complaint (when the pool has them), in a seeded order."""
    rng = random.Random(seed)
    rows = sorted(pool, key=lambda r: r["id"])
    picked = []
    for language in ("kk", "ru", "mixed"):
        candidates = [r for r in rows if r["language"] == language]
        if candidates and len(picked) < k:
            picked.append(rng.choice(candidates))
    rest = [r for r in rows if r not in picked]
    picked += rng.sample(rest, k - len(picked))
    rng.shuffle(picked)
    return picked
