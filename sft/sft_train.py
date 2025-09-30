import os, random, numpy as np, torch
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
from dotenv import load_dotenv

from config import cfg
from sft.model import build_tokenizer, build_lora_model
from sft.dataset import load_jsonl, examples_to_samples, SFTDataset
from sft.metrics import compute_metrics_builder

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def cfg_to_dict(ns):
    if hasattr(ns, "__dict__"):
        return {k: cfg_to_dict(v) for k, v in ns.__dict__.items()}
    if isinstance(ns, list):
        return [cfg_to_dict(x) for x in ns]
    return ns

def init_wandb():
    import wandb
    if not getattr(cfg.logging, "wandb", False) and not getattr(cfg.sft, "log_to_wandb", False):
        return None
    load_dotenv()
    run = wandb.init(
        project=getattr(cfg.logging, "wandb_project", "default"),
        entity=getattr(cfg.logging, "wandb_entity", None),
        name=getattr(cfg.logging, "wandb_run_name", "sft"),
        mode=getattr(cfg.logging, "wandb_mode", "online"),
        config=cfg_to_dict(cfg),
    )
    return run

def get_dtype():
    m = getattr(cfg.model, "torch_dtype", "float32")
    if m == "bfloat16" or getattr(cfg.sft, "bf16", False): return torch.bfloat16
    if getattr(cfg.sft, "fp16", False): return torch.float16
    return torch.float32

def main():
    set_seed(cfg.seed)
    run = init_wandb()

    tok   = build_tokenizer(cfg.model.name)
    dtype = get_dtype()
    model = build_lora_model(cfg.model.name, dtype, cfg.lora)
    model.print_trainable_parameters()

    # load fixed splits
    split_dir = getattr(cfg.data, "split_dir", "splits")
    sft_train_ex = load_jsonl(os.path.join(split_dir, "sft_train.jsonl"))
    sft_val_ex   = load_jsonl(os.path.join(split_dir, "sft_val.jsonl"))

    train_samples = examples_to_samples(sft_train_ex, cfg.prompts.system)
    val_samples   = examples_to_samples(sft_val_ex,   cfg.prompts.system)

    train_ds = SFTDataset(train_samples, tok, max_length=cfg.sft.max_length)
    val_ds   = SFTDataset(val_samples,   tok, max_length=cfg.sft.max_length)

    args = TrainingArguments(
        output_dir="outputs/sft-smollm",
        num_train_epochs=cfg.sft.num_epochs,
        per_device_train_batch_size=cfg.sft.batch_size,
        per_device_eval_batch_size=cfg.sft.batch_size,
        gradient_accumulation_steps=cfg.sft.grad_accum,
        learning_rate=cfg.sft.lr,
        weight_decay=cfg.sft.weight_decay,
        warmup_ratio=cfg.sft.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=20,
        eval_strategy="epoch",
        eval_steps=200,
        save_steps=200,
        save_total_limit=2,
        report_to=("wandb" if getattr(cfg.logging, "wandb", False) or getattr(cfg.sft, "log_to_wandb", False) else "none"),
        fp16=bool(getattr(cfg.sft, "fp16", False)),
        bf16=bool(getattr(cfg.sft, "bf16", False)),
        dataloader_num_workers=2,
    )

    collator   = DataCollatorForLanguageModeling(tok, mlm=False)
    metrics_fn = compute_metrics_builder(tok)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tok,
        compute_metrics=metrics_fn,
    )

    trainer.train()
    eval_out = trainer.evaluate()
    print(eval_out)

    try:
        import wandb
        if wandb.run is not None:
            wandb.log({"sft/val_exact_match": float(eval_out.get("eval_exact_match", 0.0))})
    except Exception:
        pass

    trainer.save_model("outputs/sft-smollm")
    tok.save_pretrained("outputs/sft-smollm")

    if run is not None:
        run.finish()

if __name__ == "__main__":
    main()
