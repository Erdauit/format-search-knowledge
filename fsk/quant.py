"""Where 4-bit damage lands (H7) and tokenizer fertility (H6a): the math, apart from the model run.

Notation as in HYPOTHESES.md: W is a linear layer's bf16 weight, Q_NF4(W) its NF4 version as the
QLoRA base model stores it, E = W - Q_NF4(W), and X stacks the layer's inputs (one row per token).
"""
import re

import numpy as np
import torch

KINDS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
# Layers that read the same input share one Gram matrix X^T X. down_proj reads 8960-wide inputs,
# so its Gram matrix is kept in the output space instead: (X E^T)^T (X E^T), 1536 wide.
GRAM_OF = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
           "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_out"}
GRAM_OWNER = {"q_proj", "o_proj", "gate_proj", "down_proj"}  # the layer whose hook adds to it
BOOTSTRAP_SEED = 20261212
WORD = re.compile(r"\w+")


def words(text):
    """Words for fertility: runs of letters and digits (punctuation is not a word)."""
    return len(WORD.findall(text))


def linears(model):
    """(layer index, kind, module) for the 196 linear layers of the transformer body, in order."""
    out = []
    for i, block in enumerate(model.model.layers):
        for kind in KINDS:
            parent = block.self_attn if kind in ATTENTION else block.mlp
            out.append((i, kind, getattr(parent, kind)))
    return out


def dequantized(weight_nf4):
    """Q_NF4(W) as the NF4 model computes with it, from its packed weight and quantization state."""
    import bitsandbytes.functional as F
    return F.dequantize_4bit(weight_nf4.data, weight_nf4.quant_state)


def nf4_error(weight_bf16, weight_nf4):
    """E = W - Q_NF4(W) in float32."""
    return weight_bf16.float() - dequantized(weight_nf4).float()


def damage_spectrum(E, gram, gram_in_output=False):
    """Squared singular values of X E^T, largest first, without forming X.

    gram is X^T X (input space), or (X E^T)^T (X E^T) itself if gram_in_output.
    The non-zero squared singular values of X E^T are the eigenvalues of E G E^T, and also of
    G^1/2 E^T E G^1/2; we take whichever matrix is smaller.
    """
    G = gram.double()
    if gram_in_output:
        M = G
    else:
        E = E.double()
        if E.shape[0] <= E.shape[1]:
            M = E @ G @ E.T
        else:
            vals, vecs = torch.linalg.eigh((G + G.T) / 2)
            root = (vecs * vals.clamp(min=0).sqrt()) @ vecs.T
            M = root @ E.T @ E @ root
    return torch.linalg.eigvalsh((M + M.T) / 2).clamp(min=0).flip(0)


def rank_share(spectrum, r):
    """f_r: the largest share of ||X E^T||_F^2 that a rank-r correction can remove (Eckart-Young)."""
    total = float(spectrum.sum())
    return float(spectrum[:r].sum()) / total if total > 0 else float("nan")


def bootstrap_counts(n, resamples=10_000, seed=BOOTSTRAP_SEED):
    """How often each of n paired items is drawn in each resample: a (resamples, n) matrix.
    The same matrix serves every statistic, so all CIs come from the same resamples."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(resamples, n))
    return np.stack([np.bincount(row, minlength=n) for row in draws]).astype(np.float64)


def interval(samples, level=0.95):
    """Percentile interval along the first axis."""
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(samples, [tail, 100 - tail], axis=0)
    return lo, hi


def ratio_samples(counts, num, den):
    """Bootstrap samples of sum(num) / sum(den) over resampled items. num, den: (n,) or (n, k)."""
    top, bottom = counts @ num, counts @ den
    if top.ndim > bottom.ndim:
        bottom = bottom[:, None]
    return top / bottom


def summary(estimate, samples):
    lo, hi = interval(samples)
    return {"estimate": float(estimate), "ci95": [float(lo), float(hi)]}


def spearman(a, b):
    """Spearman rank correlation (average ranks for ties)."""
    def ranks(x):
        x = np.asarray(x, dtype=float)
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        for value in np.unique(x):
            tied = x == value
            r[tied] = r[tied].mean()
        return r
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])
