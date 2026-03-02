import argparse
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from statistics import mean
from typing import Dict, List, Tuple

from datasets import load_dataset


QUALITY3_KEYS = ["helpfulness", "correctness", "coherence"]
ALL5_KEYS = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_name", type=str, default="nvidia/HelpSteer2")
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--score_mode", type=str, default="quality3", choices=["quality3", "mean5"])
    p.add_argument("--delta", type=float, default=0.5,
                   help="Near-tie threshold on composite score diff; diff < delta treated as near-tie.")
    p.add_argument("--tie_policy", type=str, default="drop", choices=["drop", "downweight"],
                   help="Policy for near-tie pairs (exact ties always dropped).")
    p.add_argument("--tie_weight", type=float, default=0.5,
                   help="Sample weight when tie_policy=downweight and diff<delta.")
    p.add_argument("--max_len_ratio", type=float, default=1.5,
                   help="If longer/shorter response length ratio exceeds this threshold, apply length_policy.")
    p.add_argument("--length_policy", type=str, default="downweight", choices=["drop", "downweight", "keep"])
    p.add_argument("--length_weight", type=float, default=0.5,
                   help="Weight for long-vs-short pairs when length_policy=downweight.")
    p.add_argument("--min_resp_chars", type=int, default=1)
    p.add_argument("--val_ratio", type=float, default=0.05,
                   help="Prompt-level split ratio (deterministic hash split).")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--out_train", type=str, required=True)
    p.add_argument("--out_val", type=str, required=True)
    p.add_argument("--out_stats", type=str, required=True)

    return p.parse_args()


def ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def stable_hash_to_unit_interval(text: str) -> float:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()
    # Use first 8 hex chars -> 32-bit int -> [0,1)
    v = int(h[:8], 16)
    return v / float(16**8)


def prompt_to_split(prompt: str, val_ratio: float) -> str:
    return "val" if stable_hash_to_unit_interval(prompt) < val_ratio else "train"


def composite_score(ex: Dict, score_mode: str) -> float:
    if score_mode == "quality3":
        keys = QUALITY3_KEYS
    elif score_mode == "mean5":
        keys = ALL5_KEYS
    else:
        raise ValueError(f"Unknown score_mode={score_mode}")
    vals = [float(ex[k]) for k in keys]
    return sum(vals) / len(vals)


def safe_text_len(s: str) -> int:
    # Simple, stable length proxy for Day1 (char length).
    # Later we can ablate token length if needed.
    return len((s or "").strip())


def jsonl_dump(path: str, rows: List[Dict]):
    ensure_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize_numeric(xs: List[float]) -> Dict:
    if not xs:
        return {"count": 0, "mean": None, "min": None, "max": None}
    xs_sorted = sorted(xs)
    n = len(xs_sorted)

    def pct(p):
        if n == 1:
            return xs_sorted[0]
        idx = min(n - 1, max(0, int(round((n - 1) * p))))
        return xs_sorted[idx]

    return {
        "count": n,
        "mean": sum(xs_sorted) / n,
        "min": xs_sorted[0],
        "p25": pct(0.25),
        "p50": pct(0.50),
        "p75": pct(0.75),
        "max": xs_sorted[-1],
    }


def main():
    args = parse_args()
    random.seed(args.seed)

    ds = load_dataset(args.dataset_name, split=args.split)

    required_cols = {"prompt", "response", "helpfulness", "correctness", "coherence", "complexity", "verbosity"}
    missing = required_cols - set(ds.column_names)
    if missing:
        raise ValueError(f"Missing columns: {missing}. Found: {ds.column_names}")

    # Group responses by prompt
    groups = defaultdict(list)
    skipped_short = 0
    for ex in ds:
        prompt = (ex["prompt"] or "").strip()
        response = (ex["response"] or "").strip()
        if not prompt or safe_text_len(response) < args.min_resp_chars:
            skipped_short += 1
            continue

        item = {
            "prompt": prompt,
            "response": response,
            "helpfulness": float(ex["helpfulness"]),
            "correctness": float(ex["correctness"]),
            "coherence": float(ex["coherence"]),
            "complexity": float(ex["complexity"]),
            "verbosity": float(ex["verbosity"]),
        }
        item["score"] = composite_score(item, args.score_mode)
        item["resp_len"] = safe_text_len(response)
        groups[prompt].append(item)

    prompts_total = len(groups)
    group_sizes = [len(v) for v in groups.values()]

    train_rows = []
    val_rows = []

    stats = {
        "config": {
            "dataset_name": args.dataset_name,
            "split": args.split,
            "score_mode": args.score_mode,
            "delta": args.delta,
            "tie_policy": args.tie_policy,
            "tie_weight": args.tie_weight,
            "max_len_ratio": args.max_len_ratio,
            "length_policy": args.length_policy,
            "length_weight": args.length_weight,
            "min_resp_chars": args.min_resp_chars,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "length_measure": "char_length",
            "split_strategy": "prompt-hash (deterministic, leakage-resistant)",
        },
        "source": {
            "num_examples_raw": len(ds),
            "num_examples_skipped_short_or_empty": skipped_short,
            "num_prompts": prompts_total,
            "group_size_summary": summarize_numeric(group_sizes),
        },
        "pair_mining": {
            "candidate_pairs_total": 0,
            "kept_pairs_total": 0,
            "kept_pairs_train": 0,
            "kept_pairs_val": 0,
            "dropped_exact_tie": 0,
            "dropped_near_tie": 0,
            "downweighted_near_tie": 0,
            "dropped_length_ratio": 0,
            "downweighted_length_ratio": 0,
            "kept_with_weight_lt_1": 0,
        },
        "distributions": {
            "score_diff_kept": [],
            "len_ratio_kept": [],
            "sample_weight_kept": [],
        },
    }

    # Build all pair combinations within each prompt
    for prompt, items in groups.items():
        if len(items) < 2:
            continue

        split_name = prompt_to_split(prompt, args.val_ratio)

        # optional sort for deterministic pair generation order
        items_sorted = sorted(items, key=lambda x: (x["score"], x["resp_len"], x["response"]))

        n = len(items_sorted)
        for i in range(n):
            for j in range(i + 1, n):
                a = items_sorted[i]
                b = items_sorted[j]
                stats["pair_mining"]["candidate_pairs_total"] += 1

                # Determine winner / loser by composite score
                diff = abs(a["score"] - b["score"])
                if a["score"] == b["score"]:
                    stats["pair_mining"]["dropped_exact_tie"] += 1
                    continue

                chosen, rejected = (a, b) if a["score"] > b["score"] else (b, a)

                # Near-tie handling
                weight = 1.0
                near_tie = diff < args.delta
                if near_tie:
                    if args.tie_policy == "drop":
                        stats["pair_mining"]["dropped_near_tie"] += 1
                        continue
                    elif args.tie_policy == "downweight":
                        weight *= float(args.tie_weight)
                        stats["pair_mining"]["downweighted_near_tie"] += 1

                # Length ratio control
                l1 = max(1, chosen["resp_len"])
                l2 = max(1, rejected["resp_len"])
                len_ratio = max(l1, l2) / min(l1, l2)

                if len_ratio > args.max_len_ratio:
                    if args.length_policy == "drop":
                        stats["pair_mining"]["dropped_length_ratio"] += 1
                        continue
                    elif args.length_policy == "downweight":
                        weight *= float(args.length_weight)
                        stats["pair_mining"]["downweighted_length_ratio"] += 1
                    elif args.length_policy == "keep":
                        pass

                row = {
                    "prompt": prompt,
                    "chosen": chosen["response"],
                    "rejected": rejected["response"],
                    "meta": {
                        "weight": round(weight, 6),
                        "score_mode": args.score_mode,
                        "score_diff": round(diff, 6),
                        "near_tie": near_tie,
                        "len_chosen": chosen["resp_len"],
                        "len_rejected": rejected["resp_len"],
                        "len_ratio": round(len_ratio, 6),
                        "chosen_scores": {
                            "helpfulness": chosen["helpfulness"],
                            "correctness": chosen["correctness"],
                            "coherence": chosen["coherence"],
                            "complexity": chosen["complexity"],
                            "verbosity": chosen["verbosity"],
                            "composite": round(chosen["score"], 6),
                        },
                        "rejected_scores": {
                            "helpfulness": rejected["helpfulness"],
                            "correctness": rejected["correctness"],
                            "coherence": rejected["coherence"],
                            "complexity": rejected["complexity"],
                            "verbosity": rejected["verbosity"],
                            "composite": round(rejected["score"], 6),
                        },
                        "split": split_name,
                    }
                }

                if split_name == "train":
                    train_rows.append(row)
                    stats["pair_mining"]["kept_pairs_train"] += 1
                else:
                    val_rows.append(row)
                    stats["pair_mining"]["kept_pairs_val"] += 1

                stats["pair_mining"]["kept_pairs_total"] += 1
                if weight < 1.0:
                    stats["pair_mining"]["kept_with_weight_lt_1"] += 1

                stats["distributions"]["score_diff_kept"].append(diff)
                stats["distributions"]["len_ratio_kept"].append(len_ratio)
                stats["distributions"]["sample_weight_kept"].append(weight)

    # Summaries
    stats["distributions"]["score_diff_kept"] = summarize_numeric(stats["distributions"]["score_diff_kept"])
    stats["distributions"]["len_ratio_kept"] = summarize_numeric(stats["distributions"]["len_ratio_kept"])
    stats["distributions"]["sample_weight_kept"] = summarize_numeric(stats["distributions"]["sample_weight_kept"])

    # Shuffle rows for training convenience
    random.shuffle(train_rows)
    random.shuffle(val_rows)

    jsonl_dump(args.out_train, train_rows)
    jsonl_dump(args.out_val, val_rows)

    ensure_dir(args.out_stats)
    with open(args.out_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[DONE] train_pairs={len(train_rows)} -> {args.out_train}")
    print(f"[DONE] val_pairs  ={len(val_rows)} -> {args.out_val}")
    print(f"[DONE] stats      -> {args.out_stats}")
    print(json.dumps({
        "kept_pairs_total": stats["pair_mining"]["kept_pairs_total"],
        "kept_pairs_train": stats["pair_mining"]["kept_pairs_train"],
        "kept_pairs_val": stats["pair_mining"]["kept_pairs_val"],
        "dropped_exact_tie": stats["pair_mining"]["dropped_exact_tie"],
        "dropped_near_tie": stats["pair_mining"]["dropped_near_tie"],
        "dropped_length_ratio": stats["pair_mining"]["dropped_length_ratio"],
        "downweighted_near_tie": stats["pair_mining"]["downweighted_near_tie"],
        "downweighted_length_ratio": stats["pair_mining"]["downweighted_length_ratio"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()