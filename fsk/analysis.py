"""The preregistered analysis of saved predictions (HYPOTHESES.md, sections 4 and 5).

A run is one predictions file, predictions/<name>_<split>.jsonl, read by load_run into
{decoder: {complaint id: record}}. A setup has three runs (seeds). Every complaint's score
is first averaged over a setup's seeds; intervals come from a paired bootstrap over
complaints (10,000 resamples, seed 20261212), the same resamples for every statistic
of one set of complaints.
"""
import json

import numpy as np

from .quant import BOOTSTRAP_SEED, bootstrap_counts, interval, spearman, words

RESAMPLES = 10_000
DECOMPOSITION = ("constraint", "search", "decision", "model")


def load_run(path):
    """{decoder: {id: record}} of one predictions file."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.setdefault(r["decoder"], {})[r["id"]] = r
    return out


def scores(runs, decoder, ids, field="score"):
    """(n,) array: a record field (the score by default) for each complaint, averaged over runs."""
    return np.mean([[run[decoder][i][field] for i in ids] for run in runs], axis=0)


def ci(values, counts):
    """Mean of per-complaint values with its 95% bootstrap interval."""
    values = np.asarray(values, dtype=float)
    lo, hi = interval(counts @ values / len(values))
    return {"estimate": float(values.mean()), "ci95": [float(lo), float(hi)]}


def ratio_ci(num, den, counts):
    """sum(num) / sum(den) with its 95% bootstrap interval, and the interval of the denominator:
    a ratio is read only if that interval excludes 0 (HYPOTHESES.md, section 5)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    lo, hi = interval((counts @ num) / (counts @ den))
    d_lo, d_hi = interval(counts @ den / len(den))
    return {"estimate": float(num.sum() / den.sum()), "ci95": [float(lo), float(hi)],
            "denominator_ci95": [float(d_lo), float(d_hi)]}


def decomposition(s):
    """The exact split of 1 - s_free, from mean scores {decoder: s}. map is the chosen MAP."""
    return {"constraint": s["cd"] - s["free"], "search": s["map"] - s["cd"],
            "decision": s["mbr"] - s["map"], "model": 1 - s["mbr"]}


def spearman_ci(a, b, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Spearman's rho of paired values with its bootstrap interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(a), size=(resamples, len(a)))
    samples = np.array([spearman(a[d], b[d]) for d in draws])
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return {"estimate": spearman(a, b), "ci95": [float(lo), float(hi)]}


def slope_ci(x, y, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Least-squares slope of y on x with its bootstrap interval."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(resamples, len(x)))
    samples = np.array([np.polyfit(x[d], y[d], 1)[0] for d in draws])
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"estimate": float(np.polyfit(x, y, 1)[0]), "ci95": [float(lo), float(hi)]}


def tokens_per_word(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"]) / max(1, words(text))


# Exploratory checks, added after the test (reported as such; not in the preregistration).

def regression_ci(y, x, controls=(), resamples=RESAMPLES, seed=BOOTSTRAP_SEED, groups=None):
    """Least-squares coefficient of x in y ~ x + controls + 1, with its bootstrap interval.
    groups: optional (n,) array of cluster labels; whole clusters are resampled (e.g. sentence pairs)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    design = np.column_stack([x, *[np.asarray(c, float) for c in controls], np.ones_like(x)])
    fit = lambda rows: np.linalg.lstsq(design[rows], y[rows], rcond=None)[0][0]
    rng = np.random.default_rng(seed)
    if groups is None:
        draws = (rng.integers(0, len(y), len(y)) for _ in range(resamples))
    else:
        labels, inverse = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inverse == k) for k in range(len(labels))]
        draws = (np.concatenate([members[k] for k in rng.integers(0, len(labels), len(labels))])
                 for _ in range(resamples))
    samples = np.array([fit(rows) for rows in draws])
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"estimate": float(fit(np.arange(len(y)))), "ci95": [float(lo), float(hi)]}


def seed_pair_deltas(runs_a, runs_b, decoder, ids):
    """(len(runs_b), len(runs_a)) matrix: mean score of run a minus mean score of run b, for every pair."""
    mean = lambda run: np.mean([run[decoder][i]["score"] for i in ids])
    return np.array([[mean(a) - mean(b) for a in runs_a] for b in runs_b])


def two_level_ci(runs_a, runs_b, decoder, ids, resamples=RESAMPLES, seed=BOOTSTRAP_SEED):
    """Mean score of setup a minus setup b. Each resample draws complaints with replacement and,
    within it, each setup's seeds with replacement (HYPOTHESES.md, section 5, robustness)."""
    A = np.array([[run[decoder][i]["score"] for i in ids] for run in runs_a])
    B = np.array([[run[decoder][i]["score"] for i in ids] for run in runs_b])
    rng = np.random.default_rng(seed)
    samples = np.empty(resamples)
    for t in range(resamples):
        rows = rng.integers(0, len(ids), len(ids))
        seeds_b = rng.integers(0, len(B), len(B))
        seeds_a = rng.integers(0, len(A), len(A))
        samples[t] = A[seeds_a][:, rows].mean() - B[seeds_b][:, rows].mean()
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"estimate": float(A.mean() - B.mean()), "ci95": [float(lo), float(hi)]}


def answer_distribution(logprobs):
    """q = softmax over the closed answer space, row by row, from log p(y | x): (n, |Y|)."""
    lp = np.asarray(logprobs, float)
    q = np.exp(lp - lp.max(axis=1, keepdims=True))
    return q / q.sum(axis=1, keepdims=True)


def answer_stats(logprobs, gold_rows, answers, fields, ks=(1, 5, 20)):
    """Per complaint, from log p over the answer space: entropy of q (nats), the largest q,
    the rank and q of the gold answer, the mean largest field marginal (the confidence of MBR),
    and the best field score among the K most probable answers (an oracle reranker)."""
    q = answer_distribution(logprobs)
    values = {f: np.array([a[f] for a in answers]) for f in fields}
    out = {k: [] for k in ("entropy", "max_q", "gold_rank", "gold_q", "mbr_confidence",
                           *[f"oracle_top{k}" for k in ks])}
    for qi, row in zip(q, gold_rows):
        field_score = np.mean([values[f] == row[f] for f in fields], axis=0)
        if field_score.max() < 1:
            raise ValueError(f"gold answer of {row.get('id')} is not in the answer space")
        gold = int(np.argmax(field_score))
        order = np.argsort(-qi, kind="stable")
        out["entropy"].append(float(-(qi * np.log(np.clip(qi, 1e-300, None))).sum()))
        out["max_q"].append(float(qi.max()))
        out["gold_rank"].append(int(np.flatnonzero(order == gold)[0]) + 1)
        out["gold_q"].append(float(qi[gold]))
        out["mbr_confidence"].append(float(np.mean([max(qi[values[f] == v].sum() for v in set(values[f]))
                                                    for f in fields])))
        for k in ks:
            out[f"oracle_top{k}"].append(float(field_score[order[:k]].max()))
    return {k: np.array(v) for k, v in out.items()}


def kl_rows(logprobs_a, logprobs_b):
    """KL(q_a || q_b) for each complaint, where q is the softmax over the answer space."""
    qa, qb = answer_distribution(logprobs_a), answer_distribution(logprobs_b)
    return (qa * (np.log(np.clip(qa, 1e-300, None)) - np.log(np.clip(qb, 1e-300, None)))).sum(axis=1)


def analyze(setups, gold, groups, map_decoder="map", tokenizer=None):
    """Every preregistered statistic that the predictions allow.

    setups: {"fs": [runs], "lora": [runs], "qlora": [runs]} (any may be missing).
    gold: {id: row}; groups: {"kk": [ids], "ru": [ids]} by main language.
    Returns a nested dict of estimates with 95% intervals.
    """
    ids = sorted(gold)
    counts = bootstrap_counts(len(ids), RESAMPLES)
    sets = {"all": ids, **groups}
    group_counts = {g: bootstrap_counts(len(v), RESAMPLES) for g, v in sets.items()}
    decoders = {"free": "free", "cd": "cd", "map": map_decoder, "mbr": "mbr"}
    out = {"n": {g: len(v) for g, v in sets.items()}, "setups": {}}

    def s(setup, decoder, these):
        return scores(setups[setup], decoders[decoder], these)

    for setup in setups:
        table = {}
        for g, these in sets.items():
            means = {d: float(s(setup, d, these).mean()) for d in decoders}
            per_seed = [float(np.mean([run[decoders["free"]][i]["score"] for i in these])) for run in setups[setup]]
            table[g] = {"score": means, "free_ci": ci(s(setup, "free", these), group_counts[g]),
                        "free_seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
                        "decomposition": decomposition(means)}
        valid = [np.mean([run["free"][i]["answer"] is not None for i in ids]) for run in setups[setup]]
        table["valid_rate_free"] = float(np.mean(valid))
        table["mean_deficit"] = float(scores(setups[setup], "mbr", ids, "deficit").mean())
        out["setups"][setup] = table

    if "fs" in setups and "lora" in setups:
        # H1: LoRA - FS on free, paired over complaints.
        out["H1"] = ci(s("lora", "free", ids) - s("fs", "free", ids), counts)
        # H2: share of model error for FS, per language; and the gain Delta per language.
        h2 = {}
        for g in groups:
            these, c = groups[g], group_counts[g]
            h2[g] = {"fs_model_share": ratio_ci(1 - s("fs", "mbr", these), 1 - s("fs", "free", these), c),
                     "delta": ci(s("lora", "free", these) - s("fs", "free", these), c)}
        if {"ru", "kk"} <= set(groups):
            d_ru = group_counts["ru"] @ (s("lora", "free", groups["ru"]) - s("fs", "free", groups["ru"])) / len(groups["ru"])
            d_kk = group_counts["kk"] @ (s("lora", "free", groups["kk"]) - s("fs", "free", groups["kk"])) / len(groups["kk"])
            lo, hi = interval(d_ru - d_kk)
            h2["delta_ru_minus_kk"] = {"estimate": h2["ru"]["delta"]["estimate"] - h2["kk"]["delta"]["estimate"],
                                       "ci95": [float(lo), float(hi)]}
        out["H2"] = h2
        # H3: constraint tax for FS and LoRA; per-example tax vs deficit for FS.
        tax = s("fs", "free", ids) - s("fs", "cd", ids)
        deficit = scores(setups["fs"], "mbr", ids, "deficit")
        out["H3"] = {"fs_cd_minus_free": ci(-tax, counts),
                     "lora_cd_minus_free": ci(s("lora", "cd", ids) - s("lora", "free", ids), counts),
                     "fs_tax_vs_deficit_spearman": spearman_ci(tax, deficit)}
        # H4: share of the FS-LoRA gap that FS + MBR recovers.
        out["H4"] = ratio_ci(s("fs", "mbr", ids) - s("fs", "free", ids),
                             s("lora", "free", ids) - s("fs", "free", ids), counts)
    if "lora" in setups and "qlora" in setups:
        out["H5a"] = {g: ci(s("qlora", "free", these) - s("lora", "free", these), group_counts[g])
                      for g, these in sets.items()}
    if "fs" in setups and tokenizer is not None:
        tpw = [tokens_per_word(tokenizer, gold[i]["text"]) for i in ids]
        out["H6b"] = {"slope_fs_score_on_tokens_per_word": slope_ci(tpw, s("fs", "free", ids)),
                      "mean_tokens_per_word": {g: float(np.mean([tpw[ids.index(i)] for i in v])) for g, v in groups.items()}}
    return out


ERROR_CAUSES = ("outside the closed list", "asserts a value the text does not state", "misses a value the text states",
                "wrong product or request", "defect read as delay", "delay read as defect", "damaged vs wrong item",
                "mixed vs one language", "kk vs ru")


def error_cause(field, gold, pred):
    """The cause of one wrong field, from the gold and the predicted value (pred None: invalid answer)."""
    from .schema import ALLOWED, NOT_STATED
    if pred is None or pred not in ALLOWED[field]:
        return "outside the closed list"
    if field in NOT_STATED:
        if gold == NOT_STATED[field]:
            return "asserts a value the text does not state"
        if pred == NOT_STATED[field]:
            return "misses a value the text states"
        return "wrong product or request"
    if field == "problem_type":
        if pred == "late":
            return "defect read as delay"
        return "delay read as defect" if gold == "late" else "damaged vs wrong item"
    return "mixed vs one language" if "mixed" in (gold, pred) else "kk vs ru"


def error_causes(runs, gold, ids, decoder="free"):
    """{cause: wrong fields per run}, averaged over runs, for the complaints in ids."""
    from .schema import FIELDS
    counts = dict.fromkeys(ERROR_CAUSES, 0)
    for run in runs:
        for i in ids:
            answer = run[decoder][i]["answer"]
            for f in FIELDS:
                pred = answer.get(f) if answer else None
                if pred != gold[i][f]:
                    counts[error_cause(f, gold[i][f], pred)] += 1
    return {k: v / len(runs) for k, v in counts.items()}
