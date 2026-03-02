#!/usr/bin/env bash
set -euo pipefail

# This script runs the default (sd133) pipeline and the conservative baseline (sd2).

bash scripts/run_sd133.sh

# Conservative ablation: sd2
BASE_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
OUT_ROOT="outputs"
DATA_DIR="${OUT_ROOT}/data"
DS_CFG="configs/ds_zero2_fp16.json"
NPROC=6

MAX_LEN_RATIO="3.0"
TRAIN_VR10="${DATA_DIR}/train_pairs_vr10.jsonl"
VAL_VR10="${DATA_DIR}/val_pairs_vr10.jsonl"
TRAIN_SD2="${DATA_DIR}/train_pairs_sd2.jsonl"
VAL_SD2="${DATA_DIR}/val_pairs_sd2.jsonl"
DPO_SD2_DIR="${OUT_ROOT}/dpo/qwen25_15b_beta0.1_sd2_v2"
REPORT_SD2_JSON="${OUT_ROOT}/reports/results_sd2.json"

echo "[Ablation] Filter pairs sd2 (min_score_diff=2.0)"
python data/filter_pairs.py \
  --in_path "${TRAIN_VR10}" \
  --out_path "${TRAIN_SD2}" \
  --min_score_diff 2.0 \
  --max_len_ratio "${MAX_LEN_RATIO}" | tee "${DATA_DIR}/filter_train_sd2.txt"

python data/filter_pairs.py \
  --in_path "${VAL_VR10}" \
  --out_path "${VAL_SD2}" \
  --min_score_diff 2.0 \
  --max_len_ratio "${MAX_LEN_RATIO}" | tee "${DATA_DIR}/filter_val_sd2.txt"

echo "[Ablation] Eval DPO on sd2 val"
python dpo/eval_dpo.py \
  --policy_path "${DPO_SD2_DIR}" \
  --ref_model "${BASE_MODEL}" \
  --val_pairs "${VAL_SD2}" \
  --batch_size 2 | tee "${REPORT_SD2_JSON}"

echo "[DONE] all pipelines finished."
echo " - sd133: outputs/reports/results_sd133.json"
echo " - sd2  : outputs/reports/results_sd2.json"