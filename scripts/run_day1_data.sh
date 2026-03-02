#!/usr/bin/env bash
set -euo pipefail

mkdir -p outputs/data

python data/inspect_helpsteer2.py | tee outputs/data/helpsteer2_inspect.txt

python data/make_pairs_helpsteer2.py \
  --delta 0.5 \
  --score_mode quality3 \
  --tie_policy drop \
  --max_len_ratio 1.5 \
  --length_policy downweight \
  --length_weight 0.5 \
  --val_ratio 0.05 \
  --out_train outputs/data/train_pairs.jsonl \
  --out_val outputs/data/val_pairs.jsonl \
  --out_stats outputs/data/pair_stats.json

echo "[OK] Day1 data done."