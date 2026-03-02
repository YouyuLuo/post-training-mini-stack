import argparse, os, json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig
import torch

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)          
    p.add_argument("--ref_model_name_or_path", type=str, required=True)      
    p.add_argument("--train_pairs", type=str, required=True)
    p.add_argument("--val_pairs", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)

    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--max_prompt_length", type=int, default=512)

    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--eval_steps", type=int, default=200)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--fp16", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--deepspeed", type=str, default=None)

    # LoRA
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # --- tokenizer ---
    tok = AutoTokenizer.from_pretrained(args.ref_model_name_or_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    # --- models ---
    policy = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
    ref = AutoModelForCausalLM.from_pretrained(args.ref_model_name_or_path)

    if args.gradient_checkpointing:
        policy.gradient_checkpointing_enable()
        policy.config.use_cache = False

    # --- dataset ---
    ds = load_dataset("json", data_files={"train": args.train_pairs, "val": args.val_pairs})

    def format_row(ex):
        
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": ex["prompt"]}],
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            prompt = f"User: {ex['prompt']}\nAssistant:"

        return {
            "prompt": prompt,
            "chosen": (ex["chosen"] or "").strip(),
            "rejected": (ex["rejected"] or "").strip(),
        }

    ds = ds.map(format_row, remove_columns=ds["train"].column_names)

    # --- TRL DPO ---
    from trl import DPOTrainer, DPOConfig
    
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    )
    
    dpo_kwargs = dict(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        deepspeed=args.deepspeed,
        fp16=args.fp16,
        remove_unused_columns=False,
    
        beta=args.beta,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
    )
    
    try:
        dpo_args = DPOConfig(evaluation_strategy="steps", **dpo_kwargs)
    except TypeError:
        dpo_args = DPOConfig(eval_strategy="steps", **dpo_kwargs)
    
    trainer = DPOTrainer(
        model=policy,
        ref_model=ref,
        args=dpo_args,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        processing_class=tok,      
        peft_config=peft_config,
    )
    

    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print(f"[DONE] DPO saved to {args.output_dir}")

if __name__ == "__main__":
    main()