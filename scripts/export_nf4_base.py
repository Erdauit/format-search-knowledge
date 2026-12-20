"""Save the NF4 base model dequantized to bf16, for QLoRA without bitsandbytes (a Mac, or the CPU).

Each of the 196 linear layers gets Q_NF4(W), the weight the QLoRA adapter was trained on and
evaluated with; every other tensor (embeddings, tied output layer, norms, biases) is bf16 in the
NF4 model too and is copied unchanged. Needs CUDA. Writes checkpoints/base_nf4_bf16 (about 3 GB),
which fsk.model.load_base(quantized=True) loads whenever the device is not cuda.

  python scripts/export_nf4_base.py
  python scripts/export_nf4_base.py --check   # also compare the two models' logits on one prompt
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fsk.model import MODEL, NF4_BASE, REVISION, load_base, load_tokenizer  # noqa: E402
from fsk.quant import dequantized, linears  # noqa: E402


def main(args):
    from transformers import AutoModelForCausalLM
    import bitsandbytes as bnb

    nf4 = load_base(quantized=True)
    n4 = sum(isinstance(m, bnb.nn.Linear4bit) for m in nf4.modules())
    layers = linears(nf4)
    if n4 != len(layers):
        raise RuntimeError(f"{n4} NF4 layers, expected the {len(layers)} transformer linears only")
    out = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda")
    with torch.no_grad():
        for (_, _, q), (_, _, w) in zip(layers, linears(out)):
            w.weight.copy_(dequantized(q.weight).to(torch.bfloat16))
    out.save_pretrained(NF4_BASE)
    load_tokenizer().save_pretrained(NF4_BASE)
    print(f"saved {NF4_BASE}")

    if args.check:
        tok = load_tokenizer()
        ids = tok("Заказ келді, бірақ телефонның экраны сынған. Верните деньги.", return_tensors="pt").to("cuda")
        with torch.no_grad():
            a, b = nf4(**ids).logits.float(), out(**ids).logits.float()
        print(f"max |logit difference| NF4 vs dequantized bf16: {(a - b).abs().max():.4f}; "
              f"same argmax on {(a.argmax(-1) == b.argmax(-1)).float().mean():.0%} of positions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    main(ap.parse_args())
