import argparse, os, json
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--policy_path", type=str, required=True)   # outputs/dpo/...
    p.add_argument("--ref_model", type=str, required=True)     # base
    p.add_argument("--val_pairs", type=str, required=True)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=2)
    return p.parse_args()

def build_prompt(tok, prompt: str) -> str:
    prompt = (prompt or "").strip()
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True
        )
    return f"User: {prompt}\nAssistant:"

@torch.no_grad()
def seq_logp(model, tok, prompts, answers, max_length):
    # compute log p(answer | prompt), only on answer tokens
    device = next(model.parameters()).device

    texts = []
    prompt_lens = []
    for p, a in zip(prompts, answers):
        p_txt = build_prompt(tok, p)
        full = p_txt + (a or "")
        texts.append(full)

        # prompt token length (for mask)
        #p_ids = tok(p_txt, truncation=True, max_length=max_length, add_special_tokens=False)["input_ids"]
        p_ids = tok(p_txt, truncation=True, max_length=max_length)["input_ids"]
        prompt_lens.append(len(p_ids))

    enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)

    out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    logits = out.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    attn2 = attn[:, 1:].float()

    log_probs = logits.log_softmax(-1)
    token_logps = torch.gather(log_probs, 2, labels.unsqueeze(2)).squeeze(2)  # [B, T-1]

    # mask: only answer tokens (exclude prompt tokens)
    B, Tm1 = token_logps.shape
    mask = torch.zeros_like(token_logps)
    for i in range(B):
        # label index aligns to token position starting from 1
        start = max(0, prompt_lens[i] - 1)  # -1 because of shift
        #mask[i, start:Tm1] = 1.0
        start = min(start, Tm1)  
        mask[i, start:Tm1] = 1.0

    mask = mask * attn2
    seq_logps = (token_logps * mask).sum(-1)
    seq_lens = mask.sum(-1).clamp_min(1.0)
    return seq_logps, seq_lens  # (sum logp, answer token count)

def load_policy(policy_path, ref_model_name):
    # policy_path is LoRA adapter checkpoint (likely)
    tok = AutoTokenizer.from_pretrained(ref_model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(ref_model_name)
    if os.path.exists(os.path.join(policy_path, "adapter_config.json")):
        policy = PeftModel.from_pretrained(base, policy_path)
    else:
        policy = AutoModelForCausalLM.from_pretrained(policy_path)
    return tok, policy

@torch.no_grad()
def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok, policy = load_policy(args.policy_path, args.ref_model)
    ref = AutoModelForCausalLM.from_pretrained(args.ref_model)

    policy.to(device).eval()
    ref.to(device).eval()

    ds = load_dataset("json", data_files={"val": args.val_pairs})["val"]

    wins = 0
    total = 0
    deltas = []
    abs_dlogps = []
    len_ratios = []
    policy_wins = 0
    ref_wins = 0
    policy_wins_norm = 0
    ref_wins_norm = 0
    wins_norm_delta = 0
    deltas_norm = []

    for i in range(0, len(ds), args.batch_size):
        batch = ds[i:i + args.batch_size]
        prompts = batch["prompt"]
        chosen = batch["chosen"]
        rejected = batch["rejected"]

        pi_c, len_c = seq_logp(policy, tok, prompts, chosen, args.max_length)
        pi_r, len_r = seq_logp(policy, tok, prompts, rejected, args.max_length)

        rf_c, _ = seq_logp(ref, tok, prompts, chosen, args.max_length)
        rf_r, _ = seq_logp(ref, tok, prompts, rejected, args.max_length)
        
        # length-normalized logp
        pi_c_n = pi_c / len_c
        pi_r_n = pi_r / len_r
        rf_c_n = rf_c / len_c
        rf_r_n = rf_r / len_r
        
        # normalized preference acc
        policy_pref_n = (pi_c_n - pi_r_n)
        ref_pref_n = (rf_c_n - rf_r_n)
        
        policy_wins_norm += (policy_pref_n > 0).sum().item()
        ref_wins_norm += (ref_pref_n > 0).sum().item()
        
        # normalized delta
        delta_n = (pi_c_n - pi_r_n) - (rf_c_n - rf_r_n)
        wins_norm_delta += (delta_n > 0).sum().item()
        deltas_norm.extend(delta_n.detach().cpu().tolist())
        
        policy_pref = (pi_c - pi_r)
        ref_pref = (rf_c - rf_r)
        policy_wins += (policy_pref > 0).sum().item()
        ref_wins += (ref_pref > 0).sum().item()

        delta = (pi_c - pi_r) - (rf_c - rf_r)
        deltas.extend(delta.detach().cpu().tolist())

        wins += (delta > 0).sum().item()
        total += delta.numel()

        abs_dlogps.extend(torch.abs((pi_c - rf_c)).detach().cpu().tolist())
        len_ratios.extend((len_c / len_r).detach().cpu().tolist())

    deltas_sorted = sorted(deltas)
    def pct(p):
        if not deltas_sorted:
            return None
        idx = int(round((len(deltas_sorted)-1)*p))
        return float(deltas_sorted[max(0, min(len(deltas_sorted)-1, idx))])

    report = {
        "win_rate_delta_gt0": wins / max(1, total),
        "delta_mean": float(sum(deltas) / max(1, len(deltas))),
        "delta_p50": pct(0.50),
        "delta_p25": pct(0.25),
        "delta_p75": pct(0.75),
        "n": total,
        "abs_logp_shift_mean": float(sum(abs_dlogps) / max(1, len(abs_dlogps))),
        "chosen_vs_rejected_len_ratio_mean": float(sum(len_ratios) / max(1, len(len_ratios))),
        "policy_pref_acc": policy_wins / max(1, total),
        "ref_pref_acc": ref_wins / max(1, total),
        "policy_pref_acc_norm": policy_wins_norm / max(1, total),
        "ref_pref_acc_norm": ref_wins_norm / max(1, total),
        "win_rate_delta_gt0_norm": wins_norm_delta / max(1, total),
    }
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()