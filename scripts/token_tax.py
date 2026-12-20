"""Exploratory: the token tax of H6(a) for three tokenizers (after the test; HYPOTHESES.md, section 8).

  python scripts/token_tax.py

On the FLORES-200 devtest pairs, tokens per word for Kazakh and Russian and the ratio
f_kk / f_ru, for Qwen2.5 (ours), Qwen3.5 and ISSAI's Qwen3.5 tokenizer with added Kazakh
tokens. Only tokenizer files are downloaded. Every interval comes from the same bootstrap
resamples of sentence pairs, so the differences between tokenizers are paired.
Writes runs/token_tax.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsk.analysis import words  # noqa: E402
from fsk.model import MODELS  # noqa: E402
from fsk.quant import bootstrap_counts, ratio_samples, summary  # noqa: E402

FILES = {"kk": "kaz_Cyrl", "ru": "rus_Cyrl"}
TOKENIZERS = {  # name: (repository, revision)
    "qwen2.5": MODELS["1.5b"],
    "qwen3.5": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "qwen3.5-kazakh": ("issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer", "cfc138fb30d63fdd5d233d2c8f2668994524cf22"),
}


def main(args):
    from transformers import AutoTokenizer
    texts = {l: (Path(args.flores) / f"{code}.devtest").read_text(encoding="utf-8").splitlines()
             for l, code in FILES.items()}
    n = len(texts["kk"])
    assert n == len(texts["ru"])
    counts = bootstrap_counts(n)
    n_words = {l: np.array([words(t) for t in texts[l]], float) for l in texts}
    out, ratios = {"corpus": "FLORES-200 devtest", "sentences": n, "tokenizers": {}}, {}
    for name, (repo, revision) in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        tokens = {l: np.array([len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts[l]], float)
                  for l in texts}
        f = {l: tokens[l].sum() / n_words[l].sum() for l in texts}
        boot = {l: ratio_samples(counts, tokens[l], n_words[l]) for l in texts}
        ratios[name] = (f["kk"] / f["ru"], boot["kk"] / boot["ru"])
        out["tokenizers"][name] = {
            "repository": repo, "revision": revision, "vocabulary": len(tok),
            "tokens_per_word": {l: summary(f[l], boot[l]) for l in texts},
            "ratio_kk_ru": summary(*ratios[name])}
        print(f"{name:15s} vocab {len(tok):7d}  kk {f['kk']:.3f}  ru {f['ru']:.3f}  kk/ru {f['kk'] / f['ru']:.3f}")
    base, base_samples = ratios["qwen2.5"]
    out["ratio_minus_qwen2.5"] = {name: summary(r - base, s - base_samples)
                                  for name, (r, s) in ratios.items() if name != "qwen2.5"}
    for name, d in out["ratio_minus_qwen2.5"].items():
        print(f"{name} - qwen2.5: {d['estimate']:+.3f} {np.round(d['ci95'], 3)}")
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("->", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores", default=str(ROOT / "data" / "external" / "flores200"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "token_tax.json"))
    main(ap.parse_args())
