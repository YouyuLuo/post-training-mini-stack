import argparse, json, os
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

from peft import LoraConfig, get_peft_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--train_pairs", type=str, required=True)
    p.add_argument("--val_pairs", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)

    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--per_device_eval_batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--eval_steps", type=int, default=200)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--fp16", action="store_true")
    #p.add_argument("--bf16", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--deepspeed", type=str, default=None)

    # LoRA
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    return p.parse_args()


def build_text(tokenizer, prompt: str, answer: str) -> str:
    prompt = (prompt or "").strip()
    answer = (answer or "").strip()
    msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return f"User: {prompt}\nAssistant: {answer}"


def tokenize_pair(ex, tokenizer, max_length: int):
    chosen_text = build_text(tokenizer, ex["prompt"], ex["chosen"])
    rejected_text = build_text(tokenizer, ex["prompt"], ex["rejected"])

    c = tokenizer(chosen_text, truncation=True, max_length=max_length)
    r = tokenizer(rejected_text, truncation=True, max_length=max_length)

    w = 1.0
    if isinstance(ex.get("meta", None), dict):
        w = float(ex["meta"].get("weight", 1.0))

    return {
        "chosen_input_ids": c["input_ids"],
        "chosen_attention_mask": c["attention_mask"],
        "rejected_input_ids": r["input_ids"],
        "rejected_attention_mask": r["attention_mask"],
        "weight": w,
    }


class PairCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        chosen = [{"input_ids": f["chosen_input_ids"], "attention_mask": f["chosen_attention_mask"]} for f in features]
        rejected = [{"input_ids": f["rejected_input_ids"], "attention_mask": f["rejected_attention_mask"]} for f in features]

        
        merged = chosen + rejected
        merged_batch = self.tokenizer.pad(merged, return_tensors="pt")

        B = len(features)
        chosen_ids = merged_batch["input_ids"][:B]
        chosen_attn = merged_batch["attention_mask"][:B]
        rejected_ids = merged_batch["input_ids"][B:]
        rejected_attn = merged_batch["attention_mask"][B:]

        weights = torch.tensor([float(f["weight"]) for f in features], dtype=torch.float32)

        return {
            "chosen_input_ids": chosen_ids,
            "chosen_attention_mask": chosen_attn,
            "rejected_input_ids": rejected_ids,
            "rejected_attention_mask": rejected_attn,
            "weight": weights,
        }


class PairwiseRMTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        #w = inputs.pop("weight")  # [B]
        inputs = dict(inputs)             
        w = inputs.pop("weight")          
        c_ids = inputs["chosen_input_ids"]
        c_attn = inputs["chosen_attention_mask"]
        r_ids = inputs["rejected_input_ids"]
        r_attn = inputs["rejected_attention_mask"]

        # concat to one forward for efficiency
        input_ids = torch.cat([c_ids, r_ids], dim=0)
        attn_mask = torch.cat([c_attn, r_attn], dim=0)

        out = model(input_ids=input_ids, attention_mask=attn_mask)
        rewards = out.logits.squeeze(-1)  # [2B]
        r_c, r_r = rewards.chunk(2, dim=0)

        diff = r_c - r_r
        per_loss = -F.logsigmoid(diff)  # [B]

        # weighted mean (avoid scale drift)
        w = w.to(per_loss.device)
        loss = (per_loss * w).sum() / (w.sum().clamp_min(1e-6))

        if return_outputs:
            return loss, {"r_chosen": r_c.detach(), "r_rejected": r_r.detach()}
        return loss


def compute_metrics(eval_pred):
    # Not used (we compute metrics in eval_rm.py for clarity)
    return {}


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    #tokenizer.padding_side = "right"
    tokenizer.padding_side = "left"

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=1,
    )
    
    model.config.pad_token_id = tokenizer.pad_token_id
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # LoRA on backbone to make RM training light
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=target_modules,
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora)

    ds = load_dataset("json", data_files={"train": args.train_pairs, "val": args.val_pairs})
    ds = ds.map(lambda ex: tokenize_pair(ex, tokenizer, args.max_length), remove_columns=ds["train"].column_names)

    collator = PairCollator(tokenizer)

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=args.logging_steps,
        #evaluation_strategy="steps",
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=args.fp16,
        # bf16=args.bf16,    
        report_to="none",
        #report_to="wandb",
        seed=args.seed,
        deepspeed=args.deepspeed,
        remove_unused_columns=False,
    )

    trainer = PairwiseRMTrainer(
        model=model,
        args=train_args,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    #trainer.save_model(args.output_dir)
    #tokenizer.save_pretrained(args.output_dir)

    print(f"[DONE] RM saved to {args.output_dir}")

    # after trainer.train()
    model = trainer.model
    try:
        model = model.merge_and_unload()
    except Exception:
        pass
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
if __name__ == "__main__":
    main()