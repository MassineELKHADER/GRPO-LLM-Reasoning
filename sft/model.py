import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

def build_tokenizer(model_name):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok

def build_lora_model(model_name, dtype, lora_cfg):
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto")
    cfg = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        target_modules=list(lora_cfg.target_modules),
        task_type="CAUSAL_LM",
        bias=getattr(lora_cfg, "bias", "none"),
    )
    return get_peft_model(base, cfg)
