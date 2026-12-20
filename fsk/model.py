"""Loading the base model in bf16 or NF4, with or without a LoRA adapter."""
import json
import os
from pathlib import Path

import torch

# The environment variable FSK_MODEL picks the model; every preregistered run uses 1.5b.
# 0.5b is the exploratory size check after the test (same tokenizer and chat template).
MODELS = {
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}
SIZE = os.environ.get("FSK_MODEL", "1.5b")
if SIZE not in MODELS:
    raise ValueError(f"FSK_MODEL={SIZE!r}; known: {', '.join(MODELS)}")
MODEL, REVISION = MODELS[SIZE]
TAG = "" if SIZE == "1.5b" else f"{SIZE}_"  # run names of any other model start with it


def nf4_config():
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16)


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def load_base(quantized=False, dtype=torch.bfloat16):
    """The base model on the GPU: NF4 with bf16 compute (embeddings and the tied output
    layer stay in bf16), or unquantized in dtype."""
    from transformers import AutoModelForCausalLM
    kwargs = {"quantization_config": nf4_config(), "dtype": torch.bfloat16} if quantized else {"dtype": dtype}
    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, device_map="cuda", **kwargs)


def load_for_eval(setup, adapter=None, dtype=torch.bfloat16):
    """fs: the base model; lora: bf16 base and adapter; qlora: NF4 base and adapter."""
    model = load_base(quantized=(setup == "qlora"), dtype=dtype)
    if setup in ("lora", "qlora"):
        from peft import PeftModel
        if not adapter:
            raise ValueError(f"{setup} needs an adapter")
        if not Path(adapter).exists():  # a Hugging Face repository id: download the adapter once
            from huggingface_hub import snapshot_download
            adapter = snapshot_download(adapter)
        base = json.loads((Path(adapter) / "adapter_config.json").read_text(encoding="utf-8"))["base_model_name_or_path"]
        if base != MODEL:
            raise ValueError(f"{adapter} was trained on {base}, not {MODEL}; set FSK_MODEL")
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()
