"""Measure the quantities HYPOTHESES.md section 6 predicts from arithmetic alone.

  python scripts/measure_model.py

Loads Qwen2.5-1.5B-Instruct in bf16 and in NF4 (double quantization, bf16
compute) and reports the parameter count, the weight memory of each and their
ratio, and the trainable parameters of LoRA at r = 8 and r = 32 on all seven
linear projections. Needs no data. Writes runs/model_check.json.
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PREDICTED = {"lora_r8": 9_232_384, "lora_r32": 36_929_536, "params": 1_543_714_304,
             "bf16_gb": 3.09, "nf4_gb": 1.14, "ratio": 2.70}


def allocated_gb():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 1e9


def free():
    gc.collect()
    torch.cuda.empty_cache()


def lora_trainable(model, r):
    config = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, bias="none",
                        target_modules=TARGETS, task_type="CAUSAL_LM")
    peft_model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    peft_model.unload()  # takes the adapters out again, so the next rank starts from the bare model
    return trainable


def main():
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found.")
    out = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "date": time.strftime("%Y-%m-%d")}

    free()
    before = allocated_gb()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    out["bf16_gb"] = round(allocated_gb() - before, 3)
    out["params"] = sum(p.numel() for p in model.parameters())
    out["revision"] = getattr(model.config, "_commit_hash", None)
    for r in (8, 32):
        out[f"lora_r{r}"] = lora_trainable(model, r)
    del model
    free()

    before = allocated_gb()
    nf4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=nf4, dtype=torch.bfloat16,
                                                 device_map="cuda")
    out["nf4_gb"] = round(allocated_gb() - before, 3)
    out["ratio"] = round(out["bf16_gb"] / out["nf4_gb"], 3)
    out["nf4_embeddings_dtype"] = str(model.get_input_embeddings().weight.dtype)
    del model
    free()

    print(f"{'quantity':<12}{'predicted':>16}{'measured':>16}")
    for key, value in PREDICTED.items():
        print(f"{key:<12}{value:>16,}{out[key]:>16,}")
    path = ROOT / "runs" / "model_check.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
