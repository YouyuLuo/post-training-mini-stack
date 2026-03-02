#!/usr/bin/env bash
set -euo pipefail

# =======================
# Config (edit if needed)
# =======================
BASE_MODEL="Qwen/Qwen2.5-1.5B-Instruct"

OUT_ROOT="outputs"
DATA_DIR="${OUT_ROOT}/data"
RM_DIR="${OUT_ROOT}/rm/qwen25_15b_rm"   
DPO_DIR="${OUT_ROOT}/dpo/qwen25_15b_beta0.1_sd133_v2"

DS_CFG="configs/ds_zero2_fp16.json"     
NPROC=6

# Pair mining config
VAL_RATIO="0.10"
DELTA="0.5"
MAX_LEN_RATIO="3.0"
MIN_SCORE_DIFF="1.333333"              

TRAIN_VR10="${DATA_DIR}/train_pairs_vr10.jsonl"
VAL_VR10="${DATA_DIR}/val_pairs_vr10.jsonl"
TRAIN_SD133="${DATA_DIR}/train_pairs_sd133.jsonl"
VAL_SD133="${DATA_DIR}/val_pairs_sd133.jsonl"

REPORT_JSON="${OUT_ROOT}/reports/results_sd133.json"
mkdir -p "${DATA_DIR}" "${OUT_ROOT}/reports"

echo "[1/6] Inspect dataset schema"
python data/inspect_helpsteer2.py | tee "${DATA_DIR}/helpsteer2_inspect.txt"

echo "[2/6] Mine base preference pairs (vr10)"
python data/make_pairs_helpsteer2.py \
  --delta "${DELTA}" \
  --score_mode quality3 \
  --tie_policy drop \
  --max_len_ratio "${MAX_LEN_RATIO}" \
  --length_policy drop \
  --val_ratio "${VAL_RATIO}" \
  --out_train "${TRAIN_VR10}" \
  --out_val "${VAL_VR10}" \
  --out_stats "${DATA_DIR}/pair_stats_vr10.json"

echo "[3/6] Filter pairs by preference strength (sd133)"
python data/filter_pairs.py \
  --in_path "${TRAIN_VR10}" \
  --out_path "${TRAIN_SD133}" \
  --min_score_diff "${MIN_SCORE_DIFF}" \
  --max_len_ratio "${MAX_LEN_RATIO}" | tee "${DATA_DIR}/filter_train_sd133.txt"

python data/filter_pairs.py \
  --in_path "${VAL_VR10}" \
  --out_path "${VAL_SD133}" \
  --min_score_diff "${MIN_SCORE_DIFF}" \
  --max_len_ratio "${MAX_LEN_RATIO}" | tee "${DATA_DIR}/filter_val_sd133.txt"

echo "[4/6] Train RM (optional but recommended)"
torchrun --nproc_per_node=${NPROC} rm/train_rm.py \
  --model_name_or_path "${BASE_MODEL}" \
  --train_pairs "${TRAIN_VR10}" \
  --val_pairs "${VAL_VR10}" \
  --output_dir "${RM_DIR}" \
  --deepspeed "${DS_CFG}" \
  --fp16 \
  --gradient_checkpointing \
  --per_device_train_batch_size 2 \
  --grad_accum 8 \
  --lr 2e-5 \
  --epochs 3

echo "[5/6] Eval RM"
python rm/eval_rm.py \
  --rm_path "${RM_DIR}" \
  --val_pairs "${VAL_VR10}" \
  --batch_size 8 | tee "${OUT_ROOT}/reports/rm_eval.json"

echo "[6/6] Eval DPO (default policy path)"
python dpo/eval_dpo.py \
  --policy_path "${DPO_DIR}" \
  --ref_model "${BASE_MODEL}" \
  --val_pairs "${VAL_SD133}" \
  --batch_size 2 | tee "${REPORT_JSON}"

echo "[DONE] sd133 pipeline finished."
echo " - RM eval: ${OUT_ROOT}/reports/rm_eval.json"
echo " - DPO eval: ${REPORT_JSON}"