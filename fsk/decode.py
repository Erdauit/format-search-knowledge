"""The four decoders of HYPOTHESES.md section 2.

free  greedy generation, parsed by fsk.scoring.parse_output
cd    greedy generation whose answer line is forced, token by token, to be one of
      the 819 canonical answers (a prefix-trie mask); the reply is free
map   the answer y with the highest log p(y | x), summed or averaged over tokens
mbr   for each field, the value with the highest marginal of q, where q is p
      restricted to the 819 answers and renormalized

An answer here is the token sequence of canonical(y) + ANSWER_SEP: Qwen's
tokenizer merges the closing quote and brace with the blank line ('"}\\n\\n' is one
token), so the separator is part of the answer's last token. log p(y | x) and
P_valid are therefore over that sequence.

Greedy means greedy: Qwen's generation_config samples (temperature 0.7, top-p
0.8) and applies a repetition penalty of 1.1, so every call here overrides them.
"""
import copy
import math
from collections import defaultdict

import torch
from transformers import (
    GenerationConfig, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList,
)

from .prompt import ANSWER_SEP
from .schema import FIELDS, all_answers, canonical
from .scoring import parse_output

MAX_NEW_TOKENS = 256


class AnswerSpace:
    """The 819 canonical answers as token sequences, and the trie over them."""

    def __init__(self, tokenizer):
        self.answers = all_answers()
        self.ids = [tokenizer(canonical(a) + ANSWER_SEP, add_special_tokens=False)["input_ids"]
                    for a in self.answers]
        self.allowed = defaultdict(set)  # prefix (tuple of ids) -> allowed next ids
        for seq in self.ids:
            for i in range(len(seq)):
                self.allowed[tuple(seq[:i])].add(seq[i])
        complete = {tuple(seq) for seq in self.ids}
        if len(complete) != len(self.ids) or complete & set(self.allowed):
            raise ValueError("two answers share a token sequence, or one is a prefix of another")
        self.lengths = torch.tensor([len(seq) for seq in self.ids])


def greedy_config(tokenizer):
    return GenerationConfig(
        do_sample=False, max_new_tokens=MAX_NEW_TOKENS, repetition_penalty=1.0,
        temperature=None, top_p=None, top_k=None,
        eos_token_id=[tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id],
        pad_token_id=tokenizer.pad_token_id,
    )


class TrieMask(LogitsProcessor):
    """Allows only trie continuations until a whole answer has been generated."""

    def __init__(self, space, prompt_length):
        self.space, self.prompt_length = space, prompt_length

    def __call__(self, input_ids, scores):
        for row in range(input_ids.shape[0]):
            prefix = tuple(input_ids[row, self.prompt_length:].tolist())
            allowed = self.space.allowed.get(prefix)
            if allowed is not None:
                mask = torch.full_like(scores[row], -math.inf)
                mask[list(allowed)] = 0
                scores[row] = scores[row] + mask
        return scores


@torch.no_grad()
class AnswerDone(StoppingCriteria):
    """Stops once a whole answer has been generated: the generated ids have left the trie."""

    def __init__(self, space, prompt_length):
        self.space, self.prompt_length = space, prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        done = []
        for row in input_ids:
            prefix = tuple(row[self.prompt_length:].tolist())
            done.append(len(prefix) > 0 and prefix not in self.space.allowed)
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


def generate(model, tokenizer, prompt, space=None, answer_only=False):
    """Greedy generation for one prompt (a list of ids); with space, the answer line
    is constrained to the 819 answers, and answer_only stops right after it.
    Returns the decoded text and its token count."""
    ids = torch.tensor([prompt], device=model.device)
    processors = LogitsProcessorList([TrieMask(space, len(prompt))]) if space else None
    stop = StoppingCriteriaList([AnswerDone(space, len(prompt))]) if space and answer_only else None
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                         generation_config=greedy_config(tokenizer), logits_processor=processors,
                         stopping_criteria=stop)
    new = out[0, len(prompt):]
    return tokenizer.decode(new, skip_special_tokens=True), len(new)


def _parts(model):
    """The transformer body and the output layer, also under a PEFT wrapper."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head


def _log_softmax_fp32(head, hidden, chunk=32768):
    """log-softmax of the output layer in float32. bf16 logits are rounded to steps of
    0.06-0.125 at their usual size, which moves a 30-token log-probability by tenths of a nat."""
    h = hidden.float()
    weight = head.weight
    logits = torch.cat([h @ weight[i:i + chunk].float().T for i in range(0, weight.shape[0], chunk)], dim=-1)
    return logits.log_softmax(-1)


@torch.no_grad()
def answer_logprobs(model, prompt, space, batch_size=16):
    """log p(y | x) of every answer, summed over its tokens: a tensor of 819 floats.

    The prompt is encoded once; its cache is then copied for each batch of answers.
    Answers are padded on the right, which cannot change the earlier positions.
    The output layer runs in float32.
    """
    body, head = _parts(model)
    ids = torch.tensor([prompt], device=model.device)
    out = body(input_ids=ids, use_cache=True)
    cache = out.past_key_values
    first = _log_softmax_fp32(head, out.last_hidden_state[:, -1])[0]
    totals = torch.empty(len(space.ids))
    for start in range(0, len(space.ids), batch_size):
        seqs = space.ids[start:start + batch_size]
        width = max(len(s) for s in seqs)
        batch = torch.zeros((len(seqs), width), dtype=torch.long)
        mask = torch.zeros((len(seqs), width))
        for i, seq in enumerate(seqs):
            batch[i, :len(seq)] = torch.tensor(seq)
            mask[i, :len(seq)] = 1
        batch, mask = batch.to(model.device), mask.to(model.device)
        copied = copy.deepcopy(cache)
        copied.batch_repeat_interleave(len(seqs))
        hidden = body(input_ids=batch, past_key_values=copied, use_cache=True).last_hidden_state
        later = _log_softmax_fp32(head, hidden[:, :-1]).gather(-1, batch[:, 1:].unsqueeze(-1)).squeeze(-1)
        lp = torch.cat([first[batch[:, 0]].unsqueeze(1), later], dim=1) * mask
        totals[start:start + len(seqs)] = lp.sum(1).cpu()
        del copied, hidden
    return totals


def map_answer(space, logprobs, normalize="sum"):
    """The joint argmax; normalize='mean' divides each log-probability by the answer's length."""
    scores = logprobs / space.lengths if normalize == "mean" else logprobs
    return dict(space.answers[int(scores.argmax())])


def mbr_answer(space, logprobs):
    """Per-field argmax of the marginals of q = softmax over the 819 answers."""
    q = torch.softmax(logprobs.double(), 0)
    out = {}
    for field in FIELDS:
        marginal = defaultdict(float)
        for answer, p in zip(space.answers, q.tolist()):
            marginal[answer[field]] += p
        out[field] = max(marginal, key=marginal.get)
    return out


def deficit(logprobs):
    """D(x) = -log P_valid(x) in nats: the mass the model puts outside the 819 answers."""
    return float(-torch.logsumexp(logprobs.double(), 0))


def decode_all(model, tokenizer, prompt, space, decoders, batch_size=16):
    """Run the requested decoders on one prompt. Returns {decoder: record}."""
    import time
    out = {}
    if "free" in decoders:
        torch.cuda.synchronize()
        t = time.perf_counter()
        text, n = generate(model, tokenizer, prompt)
        torch.cuda.synchronize()
        answer, reply = parse_output(text)
        out["free"] = {"raw": text, "answer": answer, "reply": reply, "new_tokens": n,
                       "seconds": time.perf_counter() - t}
    if "cd" in decoders:  # only the answer line: no metric uses a reply after a constrained answer
        text, n = generate(model, tokenizer, prompt, space, answer_only=True)
        answer, reply = parse_output(text)
        out["cd"] = {"raw": text, "answer": answer, "reply": reply, "new_tokens": n}
    if "map" in decoders or "mbr" in decoders:
        logprobs = answer_logprobs(model, prompt, space, batch_size)
        d = deficit(logprobs)
        if "map" in decoders:
            out["map"] = {"answer": map_answer(space, logprobs, "sum"), "deficit": d}
            out["map_mean"] = {"answer": map_answer(space, logprobs, "mean"), "deficit": d}
        if "mbr" in decoders:
            out["mbr"] = {"answer": mbr_answer(space, logprobs), "deficit": d}
        out["_logprobs"] = logprobs
    return out
