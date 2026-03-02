# Post-Training Mini-Stack (RM + DPO) on HelpSteer2

A minimal, reproducible post-training stack that covers the full workflow:

**data audit → preference pair mining → reward modeling (RM) → DPO alignment → evaluation + ablations**

> **Default configuration:** preference-strength filtering with `score_diff >= 1.33` (aka **sd133**) to improve alignment signal quality.

---

## Table of Contents

- [Highlights](#highlights)
- [Requirements](#requirements)
- [Repository Structure](#repository-structure)
- [Quickstart (End-to-End)](#quickstart-end-to-end)
  - [1) Data Audit](#1-data-audit)
  - [2) Preference Pair Mining (Base Pairs)](#2-preference-pair-mining-base-pairs)
  - [3) Preference-Strength Filtering (Default: sd133)](#3-preference-strength-filtering-default-sd133)
  - [4) Train Reward Model (RM)](#4-train-reward-model-rm)
  - [5) Evaluate Reward Model (RM)](#5-evaluate-reward-model-rm)
  - [6) Train DPO (Default: sd133)](#6-train-dpo-default-sd133)
  - [7) Evaluate DPO (Sum-Logp + Token-Normalized)](#7-evaluate-dpo-sum-logp--token-normalized)
- [Results Snapshot (Ablation: sd133 vs sd2)](#results-snapshot-ablation-sd133-vs-sd2)
- [Evaluation Notes](#evaluation-notes)
- [Reproducibility Checklist](#reproducibility-checklist)
- [Troubleshooting](#troubleshooting)
- [License / Terms](#license--terms)
- [Acknowledgements](#acknowledgements)

---

## Highlights

- **Leakage-resistant split:** prompt-hash split ensures the **same prompt never appears in both** train and val.
- **Preference pair mining features:**
  - exact / near-tie filtering
  - length-ratio control
  - sample weights
- **Reward Model (RM):** weighted pairwise log-sigmoid objective, **LoRA** for efficiency.
- **DPO:**
  - LoRA + DeepSpeed **ZeRO-2**
  - evaluation includes both:
    - **sum-logp** (length-sensitive)
    - **token-normalized** metrics (more comparable across lengths)
- **Ablation:** preference-strength threshold (**sd133 vs sd2**) shows an alignment–drift trade-off.

---

## Requirements

### Hardware (used in this project)

- **6 × RTX 3090**

### Software

- PyTorch
- Transformers
- TRL
- DeepSpeed
- PEFT

### Dataset

- `nvidia/HelpSteer2`
- **Important:** Please follow the dataset **license/terms**.

---

## Repository Structure

```
.
├── data/
│   ├── inspect_helpsteer2.py
│   ├── make_pairs_helpsteer2.py
│   └── filter_pairs.py
├── rm/
│   ├── train_rm.py
│   └── eval_rm.py
├── dpo/
│   ├── train_dpo.py
│   └── eval_dpo.py
├── configs/
│   ├── ds_zero2_fp16.json
│   └── ds_zero2_bf16.json        (optional)
└── reports/
    └── week2_report.md
```

Recommended output folders (create these yourself):

```
outputs/
  ├── data/
  ├── rm/
  └── dpo/
```

---

## Quickstart (End-to-End)

### 1) Data Audit

Run:

```bash
python data/inspect_helpsteer2.py | tee outputs/data/helpsteer2_inspect.txt
```

---

### 2) Preference Pair Mining (Base Pairs)

Example configuration used in this project:

- `score_mode` = `quality3` (helpfulness/correctness/coherence)
- `tie_policy` = `drop`
- `val_ratio` = `0.10` (prompt-hash split)
- `length_policy` = `drop`
- `max_len_ratio` = `3.0`
- `delta` = `0.5` (minimum score gap for a non-tie)

Run:

```bash
python data/make_pairs_helpsteer2.py   --delta 0.5   --score_mode quality3   --tie_policy drop   --max_len_ratio 3.0   --length_policy drop   --val_ratio 0.10   --out_train outputs/data/train_pairs_vr10.jsonl   --out_val outputs/data/val_pairs_vr10.jsonl   --out_stats outputs/data/pair_stats_vr10.json
```

---

### 3) Preference-Strength Filtering (Default: sd133)

Default filtering:

- `min_score_diff` = `1.333333` (**sd133**)
- `max_len_ratio` = `3.0`

Train split:

```bash
python data/filter_pairs.py   --in_path outputs/data/train_pairs_vr10.jsonl   --out_path outputs/data/train_pairs_sd133.jsonl   --min_score_diff 1.333333   --max_len_ratio 3.0
```

Val split:

```bash
python data/filter_pairs.py   --in_path outputs/data/val_pairs_vr10.jsonl   --out_path outputs/data/val_pairs_sd133.jsonl   --min_score_diff 1.333333   --max_len_ratio 3.0
```

---

### 4) Train Reward Model (RM)

DeepSpeed ZeRO-2 config example: `configs/ds_zero2_fp16.json`

```json
{
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": 1.0,
  "fp16": { "enabled": true },
  "zero_optimization": {
    "stage": 2,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_scatter": true
  }
}
```

Train:

```bash
torchrun --nproc_per_node=6 rm/train_rm.py   --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct   --train_pairs outputs/data/train_pairs_vr10.jsonl   --val_pairs outputs/data/val_pairs_vr10.jsonl   --output_dir outputs/rm/qwen25_15b_rm   --deepspeed configs/ds_zero2_fp16.json   --fp16   --gradient_checkpointing   --per_device_train_batch_size 2   --grad_accum 8   --lr 2e-5   --epochs 3
```

---

### 5) Evaluate Reward Model (RM)

Eval:

```bash
python rm/eval_rm.py   --rm_path outputs/rm/qwen25_15b_rm   --val_pairs outputs/data/val_pairs_vr10.jsonl   --batch_size 8
```

---

### 6) Train DPO (Default: sd133)

Train:

```bash
torchrun --nproc_per_node=6 dpo/train_dpo.py   --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct   --ref_model_name_or_path Qwen/Qwen2.5-1.5B-Instruct   --train_pairs outputs/data/train_pairs_sd133.jsonl   --val_pairs outputs/data/val_pairs_sd133.jsonl   --output_dir outputs/dpo/qwen25_15b_beta0.1_sd133_v2   --beta 0.1   --deepspeed configs/ds_zero2_fp16.json   --fp16   --gradient_checkpointing   --per_device_train_batch_size 1   --grad_accum 8   --lr 1e-5   --epochs 2
```

---

### 7) Evaluate DPO (Sum-Logp + Token-Normalized)

Eval:

```bash
python dpo/eval_dpo.py   --policy_path outputs/dpo/qwen25_15b_beta0.1_sd133_v2   --ref_model Qwen/Qwen2.5-1.5B-Instruct   --val_pairs outputs/data/val_pairs_sd133.jsonl   --batch_size 2
```

---

## Results Snapshot (Ablation: sd133 vs sd2)

Ablation compares different preference-strength thresholds.

| Setting | Threshold | Δ-win-rate | Δ-mean | n | Note |
|---|---:|---:|---:|---:|---|
| **sd133** (default) | score_diff ≥ 1.33 | 0.611 | +0.540 | 208 | Higher alignment gain, but tends to produce higher drift |
| **sd2** (conservative) | score_diff ≥ 2.0 | 0.569 | +0.250 | 102 | Lower drift, but weaker alignment signal |

See: `reports/week2_report.md`

---

## Evaluation Notes

- Preference pairs are constructed from **scalar ratings**. Weak preference signals can reduce DPO effectiveness.
- **Sum-logp** metrics are length-sensitive: longer responses often have larger (more negative) total log-prob magnitude.
- This repo reports both:
  - **sum-logp** (for completeness)
  - **token-normalized** metrics (**recommended** for comparison)

---

## Reproducibility Checklist

- Use prompt-hash split to avoid leakage between train/val.
- Log:
  - dataset version / commit hash (if applicable)
  - model name + revision
  - training seed(s)
  - exact filtering thresholds and mining config
- Save:
  - mined pair stats JSON
  - filtered train/val JSONL
  - evaluation outputs and summaries

---

## Troubleshooting

- **OOM**
  - reduce `per_device_*_batch_size`
  - increase `grad_accum`
  - enable `gradient_checkpointing`
  - consider **bf16** if your stack supports it (`configs/ds_zero2_bf16.json`)
- **DPO instability**
  - lower learning rate
  - adjust `beta`
  - tighten preference-strength threshold (e.g., **sd2**)

---

## License / Terms

- Always comply with:
  - dataset license/terms (`nvidia/HelpSteer2`)
  - base model license/terms
  - dependencies’ licenses

---

## Acknowledgements

This project builds on the open-source ecosystem around **Transformers**, **TRL**, **DeepSpeed**, and **PEFT**.
