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
    return len(tokenizer(text, add_special_tokens=False)["input_ids"]) / max(1, len(words(text)))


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
