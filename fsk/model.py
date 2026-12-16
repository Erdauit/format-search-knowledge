"""Loading the base model in bf16 or NF4, with or without a LoRA adapter."""
import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"  # the weights every run uses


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
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()
