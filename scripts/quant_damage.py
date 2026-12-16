"""H6(a) and H7(a)-(d) on parallel FLORES-200 sentences: where NF4 damage lands, by language.

The Kazakh and Russian versions of the same sentences, so only the language changes. Never run
on complaints. Each sentence follows the same prefix, "<|im_start|>user\n", as a complaint does in
the real prompt; without it the first sentence token sits at position 0, where Qwen puts its huge
attention-sink activations, and shorter (Russian) sentences would get more of that token's weight.
Every statistic below uses the sentence's own tokens only. Writes the summary to runs/h7_flores.json and per-sentence numbers to
runs/h7_flores_detail.pt (git-ignored).

  H6(a)  tokens per word (fertility) and tokens per sentence pair, Kazakh over Russian.
  H7(a)  KL(p_bf16 || p_NF4) of next-token distributions, per sentence and per token. Its floor
         is the KL between two bf16 runs that differ only in batch size (numerical noise).
         The NLL of the true next token under each model is reported beside it.
  H7(b)  rho = mean over tokens of ||E x|| / ||W x|| for each of the 196 linear layers.
  H7(c)  the tail of each layer's input, max|x| / rms(x) per token, and the largest |x| seen.
  H7(d)  f_r, the share of ||X E^T||_F^2 in the top r singular values of X E^T (r = 8, 32).

CIs are paired bootstraps over sentence pairs (10,000 resamples, seed 20261212), one resample
matrix for every statistic. f_r has no CI: it is a property of the whole stacked X.
The repair by trained adapters, the rest of H7(d), needs the final adapters and comes later.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fsk.decode import _log_softmax_fp32  # noqa: E402
from fsk.model import MODEL, REVISION, load_base, load_tokenizer  # noqa: E402
from fsk.quant import (BOOTSTRAP_SEED, GRAM_OF, GRAM_OWNER, bootstrap_counts, damage_spectrum,  # noqa: E402
                       dequantized, linears, nf4_error, rank_share, ratio_samples, spearman,
                       summary, words)

FILES = {"kk": "kaz_Cyrl", "ru": "rus_Cyrl"}
RANKS = (8, 32)
PREFIX = "<|im_start|>user\n"
KEEP_SPECTRUM = 64


def read_flores(folder, split, limit=None):
    texts = {}
    for lang, code in FILES.items():
        lines = (Path(folder) / f"{code}.{split}").read_text(encoding="utf-8").splitlines()
        texts[lang] = lines[:limit] if limit else lines
    if len(texts["kk"]) != len(texts["ru"]):
        raise ValueError(f"{split}: {len(texts['kk'])} Kazakh lines but {len(texts['ru'])} Russian")
    return texts


def fertility(tokenizer, texts):
    counts = bootstrap_counts(len(texts["kk"]))
    tokens = {l: np.array([len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts[l]], float)
              for l in texts}
    n_words = {l: np.array([words(t) for t in texts[l]], float) for l in texts}
    f = {l: tokens[l].sum() / n_words[l].sum() for l in texts}
    boot = {l: ratio_samples(counts, tokens[l], n_words[l]) for l in texts}
    return {"sentences": len(texts["kk"]),
            "tokens": {l: int(tokens[l].sum()) for l in texts},
            "words": {l: int(n_words[l].sum()) for l in texts},
            "tokens_per_word": {l: round(float(f[l]), 4) for l in texts},
            "fertility_ratio_kk_ru": summary(f["kk"] / f["ru"], boot["kk"] / boot["ru"]),
            "token_ratio_kk_ru": summary(tokens["kk"].sum() / tokens["ru"].sum(),
                                         ratio_samples(counts, tokens["kk"], tokens["ru"]))}


@torch.no_grad()
def check_dequantization(bf16, nf4):
    """The NF4 layers compute with exactly Q_NF4(W) as dequantized here, and the overall size of E."""
    pairs = list(zip(linears(bf16), linears(nf4)))
    worst = 0.0
    for (_, _, _), (_, _, q) in (pairs[0], pairs[len(pairs) // 2], pairs[-1]):
        x = torch.randn(8, q.in_features, device="cuda", dtype=torch.bfloat16)
        want = x @ dequantized(q.weight).T
        if q.bias is not None:
            want = want + q.bias
        got, want = q(x).float(), want.float()
        worst = max(worst, float((got - want).abs().max() / want.abs().max()))
    err = sq = 0.0
    for (_, _, m), (_, _, q) in pairs:
        err += float(nf4_error(m.weight, q.weight).pow(2).sum())
        sq += float(m.weight.float().pow(2).sum())
    return {"nf4_forward_vs_dequantized_max_rel_diff": worst, "relative_weight_error": (err / sq) ** 0.5}


class Recorder:
    """Forward hooks on the bf16 model's linear layers. Each call adds the batch's real tokens to
    per-sentence sums (rho, tail), to the layer's Gram matrix, and to ||X E^T||_F^2 for a check."""

    def __init__(self, bf16, nf4):
        self.layers = [(i, kind, m, q) for (i, kind, m), (_, _, q) in zip(linears(bf16), linears(nf4))]
        self.active = False
        self.mask = self.sentence = None
        for j, (_, _, m, _) in enumerate(self.layers):
            m.register_forward_hook(self._hook(j))

    def reset(self, n):
        L = len(self.layers)
        self.rho = torch.zeros(L, n, dtype=torch.float64, device="cuda")
        self.tail = torch.zeros_like(self.rho)
        self.absmax = torch.zeros(L, dtype=torch.float64, device="cuda")
        self.err_sq = torch.zeros(L, dtype=torch.float64, device="cuda")
        self.gram = {}

    def _hook(self, j):
        i, kind, module, q = self.layers[j]

        def hook(_module, args, _output):
            if not self.active:
                return
            x = args[0][self.mask].float()
            W = module.weight.float()
            E = W - dequantized(q.weight).float()
            wx, ex = x @ W.T, x @ E.T
            self.rho[j].index_add_(0, self.sentence, (ex.norm(dim=-1) / wx.norm(dim=-1)).double())
            rms = x.pow(2).mean(-1).sqrt()
            self.tail[j].index_add_(0, self.sentence, (x.abs().amax(-1) / rms).double())
            self.absmax[j] = torch.maximum(self.absmax[j], x.abs().max().double())
            self.err_sq[j] += ex.pow(2).sum(dtype=torch.float64)
            if kind in GRAM_OWNER:
                y = ex if kind == "down_proj" else x
                key = (i, GRAM_OF[kind])
                if key not in self.gram:
                    self.gram[key] = torch.zeros(y.shape[1], y.shape[1], device="cuda")
                self.gram[key].addmm_(y.T, y)
        return hook

    def spectra(self):
        out = []
        for i, kind, m, q in self.layers:
            gram = self.gram[(i, GRAM_OF[kind])]
            if kind == "down_proj":
                s = damage_spectrum(None, gram, gram_in_output=True)
            else:
                s = damage_spectrum(nf4_error(m.weight, q.weight), gram)
            out.append(s.cpu())
        return out


def compare(head_p, hidden_p, head_q, hidden_q, targets):
    """Summed KL(p || q) over positions, and the summed NLL of the targets under p and under q.
    Both output layers in float32."""
    lp, lq = _log_softmax_fp32(head_p, hidden_p), _log_softmax_fp32(head_q, hidden_q)
    rows = torch.arange(len(targets), device=lp.device)
    return (float((lp.exp() * (lp - lq)).sum()), -float(lp[rows, targets].sum()), -float(lq[rows, targets].sum()))


@torch.no_grad()
def run_language(texts, tokenizer, bf16, nf4, rec, batch_size):
    ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    prefix = tokenizer(PREFIX, add_special_tokens=False)["input_ids"]
    P = len(prefix)
    n = len(ids)
    rec.reset(n)
    kl, floor, positions, nll_bf16, nll_nf4 = (np.zeros(n) for _ in range(5))
    order = sorted(range(n), key=lambda s: -len(ids[s]))  # longest first: memory peaks early
    started = time.time()
    for start in range(0, n, batch_size):
        batch = order[start:start + batch_size]
        width = P + max(len(ids[s]) for s in batch)
        inp = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        own = torch.zeros((len(batch), width), dtype=torch.bool)  # the sentence's own tokens
        for b, s in enumerate(batch):
            T = len(ids[s])
            inp[b, :P + T] = torch.tensor(prefix + ids[s])
            attention[b, :P + T] = 1
            own[b, P:P + T] = True
        inp, attention, own = inp.cuda(), attention.cuda(), own.cuda()
        rec.mask = own
        rec.sentence = torch.tensor(batch, device="cuda")[:, None].expand_as(own)[own]
        rec.active = True
        hb = bf16.model(input_ids=inp, attention_mask=attention).last_hidden_state
        rec.active = False
        hq = nf4.model(input_ids=inp, attention_mask=attention).last_hidden_state
        for b, s in enumerate(batch):
            T = len(ids[s])
            if T < 2:
                continue
            at = slice(P, P + T - 1)  # inputs: sentence tokens 0..T-2; targets: tokens 1..T-1
            targets = inp[b, P + 1:P + T]
            kl[s], nll_bf16[s], nll_nf4[s] = compare(bf16.lm_head, hb[b, at], nf4.lm_head, hq[b, at], targets)
            alone = bf16.model(input_ids=inp[b:b + 1, :P + T]).last_hidden_state[0, at]
            floor[s] = compare(bf16.lm_head, hb[b, at], bf16.lm_head, alone, targets)[0]
            positions[s] = T - 1
    forward_seconds = time.time() - started
    spectra = rec.spectra()
    check = [abs(float(s.sum()) - float(e)) / float(e) for s, e in zip(spectra, rec.err_sq.cpu())]
    return {"tokens": np.array([len(x) for x in ids], float), "kl": kl, "floor": floor, "positions": positions,
            "nll_bf16": nll_bf16, "nll_nf4": nll_nf4,
            "seconds": {"forward": round(forward_seconds, 1), "spectra": round(time.time() - started - forward_seconds, 1)},
            "rho": rec.rho.cpu().numpy(), "tail": rec.tail.cpu().numpy(), "absmax": rec.absmax.cpu().numpy(),
            "spectra": spectra, "spectrum_vs_direct_max_rel_diff": max(check)}


def analyse(res, counts, layer_names):
    kk, ru = res["kk"], res["ru"]
    n = len(kk["kl"])
    d = kk["kl"] - ru["kl"]
    per_token = {l: ratio_samples(counts, res[l]["kl"], res[l]["positions"]) for l in res}
    floor_token = {l: res[l]["floor"].sum() / res[l]["positions"].sum() for l in res}
    kl_token = {l: res[l]["kl"].sum() / res[l]["positions"].sum() for l in res}
    h7a = {
        "kl_per_sentence": {"kk": float(kk["kl"].mean()), "ru": float(ru["kl"].mean()),
                            "kk_minus_ru": summary(d.mean(), counts @ d / n)},
        "kl_per_token": {"kk": float(kl_token["kk"]), "ru": float(kl_token["ru"]),
                         "kk_minus_ru": summary(kl_token["kk"] - kl_token["ru"], per_token["kk"] - per_token["ru"])},
        "floor_per_token": {l: float(floor_token[l]) for l in res},
        "floor_share_of_kl": {l: float(floor_token[l] / kl_token[l]) for l in res},
        "nll_per_token": {l: {m: float(res[l][f"nll_{m}"].sum() / res[l]["positions"].sum()) for m in ("bf16", "nf4")}
                          for l in res},
    }
    lo = h7a["kl_per_sentence"]["kk_minus_ru"]["ci95"][0]
    h7a["supported"] = bool(lo > 0)

    stat, boot = {}, {}
    for name in ("rho", "tail"):
        for l in res:
            stat[name, l] = res[l][name].sum(1) / res[l]["tokens"].sum()
            boot[name, l] = ratio_samples(counts, res[l][name].T, res[l]["tokens"])
    layers = []
    for j, (i, kind) in enumerate(layer_names):
        row = {"layer": i, "kind": kind}
        for name in ("rho", "tail"):
            row[name] = {l: float(stat[name, l][j]) for l in res}
            row[name]["kk_minus_ru"] = summary(stat[name, "kk"][j] - stat[name, "ru"][j],
                                               boot[name, "kk"][:, j] - boot[name, "ru"][:, j])
        row["absmax"] = {l: float(res[l]["absmax"][j]) for l in res}
        for r in RANKS:
            row[f"f{r}"] = {l: rank_share(res[l]["spectra"][j], r) for l in res}
        layers.append(row)

    def sign(rows, name):
        above = sum(x[name]["kk_minus_ru"]["ci95"][0] > 0 for x in rows)
        below = sum(x[name]["kk_minus_ru"]["ci95"][1] < 0 for x in rows)
        return {"kk_above_ru": above, "kk_below_ru": below, "ci_includes_0": len(rows) - above - below}

    kinds = sorted({k for _, k in layer_names}, key=[k for _, k in layer_names].index)
    by_kind = {k: {f"{name}_{l}": float(np.mean([x[name][l] for x in layers if x["kind"] == k]))
                   for name in ("rho", "tail", "f8", "f32") for l in res} for k in kinds}
    d_rho = [x["rho"]["kk_minus_ru"]["estimate"] for x in layers]
    d_tail = [x["tail"]["kk_minus_ru"]["estimate"] for x in layers]
    rho_up = [x["rho"]["kk_minus_ru"]["ci95"][0] > 0 for x in layers]
    tail_up = [x["tail"]["kk_minus_ru"]["ci95"][0] > 0 for x in layers]
    tail_not_up = [x["tail"]["kk_minus_ru"]["ci95"][0] <= 0 for x in layers]
    summary_ = {
        "h7b_rho_layers": sign(layers, "rho"),
        "h7b_median_relative_gap": float(np.median([x["rho"]["kk_minus_ru"]["estimate"] / x["rho"]["ru"] for x in layers])),
        "h7c_tail_layers": sign(layers, "tail"),
        "h7c_spearman_gap_rho_vs_gap_tail": spearman(d_rho, d_tail),
        "h7c_rho_up_with_tail_up": int(sum(a and b for a, b in zip(rho_up, tail_up))),
        "h7c_rho_up_without_tail_up": int(sum(a and b for a, b in zip(rho_up, tail_not_up))),
        "h7d_spearman_f32_vs_tail": {l: spearman([x["f32"][l] for x in layers], [x["tail"][l] for x in layers]) for l in res},
        "h7d_spearman_f32_vs_absmax": {l: spearman([x["f32"][l] for x in layers], [x["absmax"][l] for x in layers]) for l in res},
        "by_kind": by_kind,
    }
    return h7a, layers, summary_


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores", default=str(ROOT / "data" / "external" / "flores200"))
    ap.add_argument("--split", default="devtest")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="first N sentence pairs only (to try the script)")
    ap.add_argument("--out", default=str(ROOT / "runs" / "h7_flores.json"))
    args = ap.parse_args()
    started = time.time()

    tokenizer = load_tokenizer()
    h6a = {split: fertility(tokenizer, read_flores(args.flores, split, args.limit)) for split in ("devtest", "dev")}
    print("H6(a) tokens per word kk/ru:", h6a[args.split]["fertility_ratio_kk_ru"],
          "| tokens per sentence pair kk/ru:", h6a[args.split]["token_ratio_kk_ru"])

    texts = read_flores(args.flores, args.split, args.limit)
    bf16, nf4 = load_base().eval(), load_base(quantized=True).eval()
    checks = check_dequantization(bf16, nf4)
    print("checks:", checks)
    rec = Recorder(bf16, nf4)
    torch.cuda.reset_peak_memory_stats()
    res = {}
    for lang in ("kk", "ru"):
        res[lang] = run_language(texts[lang], tokenizer, bf16, nf4, rec, args.batch_size)
        rec.gram.clear()
        torch.cuda.empty_cache()
        print(f"{lang}: {int(res[lang]['tokens'].sum())} tokens, {res[lang]['seconds']}, "
              f"spectrum check {res[lang]['spectrum_vs_direct_max_rel_diff']:.1e}")

    counts = bootstrap_counts(len(texts["kk"]))
    names = [(i, kind) for i, kind, _, _ in rec.layers]
    h7a, layers, summ = analyse(res, counts, names)
    checks["spectrum_vs_direct_max_rel_diff"] = max(res[l]["spectrum_vs_direct_max_rel_diff"] for l in res)
    out = {
        "what": "H6(a) and H7(a)-(d) on parallel FLORES-200 sentences (kaz_Cyrl, rus_Cyrl)",
        "model": MODEL, "revision": REVISION, "corpus": f"FLORES-200 {args.split}",
        "sentence_pairs": len(texts["kk"]), "limit": args.limit,
        "bootstrap": {"resamples": int(counts.shape[0]), "seed": BOOTSTRAP_SEED, "paired_over": "sentence pairs"},
        "prefix": PREFIX,
        "kl_positions": "inputs are sentence tokens 0..T-2, targets tokens 1..T-1 (the prefix is context only)",
        "output_layer": "float32 for both models",
        "checks": checks,
        "h6a": h6a, "h7a": h7a, "summary": summ, "layers": layers,
        "seconds": round(time.time() - started, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    detail = {l: {k: (torch.tensor(v) if isinstance(v, np.ndarray) else v) for k, v in res[l].items() if k != "spectra"}
              for l in res}
    for l in res:
        detail[l]["spectra_top"] = torch.stack([s[:KEEP_SPECTRUM] for s in res[l]["spectra"]])
        detail[l]["spectra_total"] = torch.stack([s.sum() for s in res[l]["spectra"]])
    torch.save(detail, Path(args.out).with_name(Path(args.out).stem + "_detail.pt"))

    print("H7(a) KL per sentence kk - ru:", h7a["kl_per_sentence"]["kk_minus_ru"], "supported:", h7a["supported"])
    print("NLL per token:", h7a["nll_per_token"])
    print("H7(a) KL per token:", {l: round(h7a["kl_per_token"][l], 4) for l in ("kk", "ru")},
          "floor share:", {l: round(v, 3) for l, v in h7a["floor_share_of_kl"].items()})
    print("H7(b) rho layers:", summ["h7b_rho_layers"], "median relative gap", round(summ["h7b_median_relative_gap"], 4))
    print("H7(c) tail layers:", summ["h7c_tail_layers"], "spearman", round(summ["h7c_spearman_gap_rho_vs_gap_tail"], 3))
    print(f"-> {args.out} ({out['seconds']} s, peak {out['peak_memory_gb']} GB)")


if __name__ == "__main__":
    main()
