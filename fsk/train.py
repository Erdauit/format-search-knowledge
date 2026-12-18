"""Pieces of LoRA and QLoRA training that do not need a GPU to be tested.

One example is a prompt (the shared instruction and the complaint, no exemplars)
and a target (the canonical JSON line, a blank line, the reference reply and
<|im_end|>). The loss is token-level cross-entropy on target tokens only:

    L = -(1/|T|) * sum_{t in T} log p(y_t | x, y_<t)

where T is every target position of the examples in one optimizer step.
"""
import math

import torch
import torch.nn.functional as F

from .prompt import ANSWER_SEP, prompt_ids, target
from .schema import FIELDS, canonical

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode_example(tokenizer, row, max_length):
    """(prompt ids, target ids) of a training row, or None if longer than max_length."""
    prompt = prompt_ids(tokenizer, row["text"])
    answer = tokenizer(target(row) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(prompt) + len(answer) > max_length:
        return None
    return prompt, answer


def target_logits(model, prompt, answer):
    """Logits at the positions that predict the target tokens (one example)."""
    ids = torch.tensor([prompt + answer], device=model.device)
    # The last len(answer) + 1 positions: the first predicts answer[0], the very last
    # predicts past the end and is dropped. Computing only these saves the output
    # layer on the prompt, which is most of the sequence.
    logits = model(input_ids=ids, logits_to_keep=len(answer) + 1).logits[0, :-1]
    return logits


def summed_target_loss(model, prompt, answer):
    """Sum over target tokens of -log p, in float32."""
    logits = target_logits(model, prompt, answer)
    labels = torch.tensor(answer, device=logits.device)
    return F.cross_entropy(logits.float(), labels, reduction="sum")


def encode_answer(tokenizer, row):
    """(prompt ids, answer ids) with only the JSON line and the blank line as the answer: the part
    every labeled complaint has, validation complaints included (they have no reference reply).
    These answer tokens are a prefix of the training target's tokens."""
    prompt = prompt_ids(tokenizer, row["text"])
    answer = tokenizer(canonical({k: row[k] for k in FIELDS}) + ANSWER_SEP, add_special_tokens=False)["input_ids"]
    return prompt, answer


def language_group(row):
    """kk or ru by main language, as in the analysis plan: mixed goes by its main_language."""
    if row["language"] == "mixed":
        return row.get("main_language") or "ru"
    return row["language"]


@torch.no_grad()
def answer_loss(model, items):
    """Mean -log p per answer token over (prompt, answer, group) items: {"all": .., "kk": .., "ru": ..}.
    For watching a run only; the number of steps is fixed and never chosen from this."""
    was_training = model.training
    model.eval()
    sums, counts = {}, {}
    for prompt, answer, group in items:
        value = float(summed_target_loss(model, prompt, answer))
        for key in ("all", group):
            sums[key] = sums.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + len(answer)
    if was_training:
        model.train()
    return {key: sums[key] / counts[key] for key in sums}


def step_count(n_examples, epochs, batch_size):
    return math.ceil(epochs * n_examples / batch_size)


def batches(examples, batch_size, steps, seed):
    """Lists of examples for each optimizer step: seeded shuffles of the whole set,
    one after another, cut into batches of batch_size."""
    import random
    rng = random.Random(seed)
    order = []
    while len(order) < steps * batch_size:
        epoch = list(range(len(examples)))
        rng.shuffle(epoch)
        order += epoch
    return [[examples[i] for i in order[s * batch_size:(s + 1) * batch_size]] for s in range(steps)]
