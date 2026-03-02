import argparse, json, os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftConfig, PeftModel

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rm_path", type=str, required=True)
    p.add_argument("--val_pairs", type=str, required=True)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=8)
    return p.parse_args()

def build_text(tokenizer, prompt: str, answer: str) -> str:
    prompt = (prompt or "").strip()
    answer = (answer or "").strip()
    msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return f"User: {prompt}\nAssistant: {answer}"

def load_rm_with_optional_lora(rm_path: str):
    # if adapter_config.json exists -> PEFT adapter
    adapter_cfg = os.path.join(rm_path, "adapter_config.json")
    if os.path.exists(adapter_cfg):
        peft_cfg = PeftConfig.from_pretrained(rm_path)
        base = AutoModelForSequenceClassification.from_pretrained(
            peft_cfg.base_model_name_or_path,
            num_labels=1,
        )
        model = PeftModel.from_pretrained(base, rm_path)
        return model
    # else -> merged/full model
    return AutoModelForSequenceClassification.from_pretrained(rm_path, num_labels=1)

@torch.no_grad()
def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.rm_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  

    model = load_rm_with_optional_lora(args.rm_path).to(device)
    model.eval()

    
    model.config.pad_token_id = tokenizer.pad_token_id

    ds = load_dataset("json", data_files={"val": args.val_pairs})["val"]

    correct, total = 0, 0
    margins = []

    for i in range(0, len(ds), args.batch_size):
        batch = ds[i:i + args.batch_size]
        prompts = batch["prompt"]
        chosens = batch["chosen"]
        rejecteds = batch["rejected"]

        chosen_texts = [build_text(tokenizer, p, a) for p, a in zip(prompts, chosens)]
        rejected_texts = [build_text(tokenizer, p, a) for p, a in zip(prompts, rejecteds)]

        c = tokenizer(chosen_texts, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt").to(device)
        r = tokenizer(rejected_texts, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt").to(device)

        rc = model(**c).logits.squeeze(-1)
        rr = model(**r).logits.squeeze(-1)

        diff = (rc - rr)
        margins.extend(diff.detach().cpu().tolist())
        correct += (diff > 0).sum().item()
        total += diff.numel()

    acc = correct / max(1, total)
    margins_sorted = sorted(margins)
    def pct(p):
        if not margins_sorted:
            return None
        idx = int(round((len(margins_sorted)-1)*p))
        return float(margins_sorted[max(0, min(len(margins_sorted)-1, idx))])

    report = {
        "pairwise_acc": acc,
        "margin_mean": float(sum(margins)/max(1,len(margins))),
        "margin_p50": pct(0.50),
        "margin_p25": pct(0.25),
        "margin_p75": pct(0.75),
        "n": total,
    }
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()