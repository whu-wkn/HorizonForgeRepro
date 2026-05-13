#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
PYTHONPATH_DIR="${PYTHONPATH_DIR:-$DRIVESTUDIO_DIR}"

RAW_DIR="${RAW_DIR:-$DRIVESTUDIO_DIR/data/waymo/raw}"
PROCESSED_DIR="${PROCESSED_DIR:-$DRIVESTUDIO_DIR/data/waymo/processed}"
SPLIT="${SPLIT:-training}"
SCENE_IDS="${SCENE_IDS:-23}"
WORKERS="${WORKERS:-1}"
PROCESS_KEYS="${PROCESS_KEYS:-images lidar calib pose dynamic_masks objects}"

echo "[preprocess] ROOT_DIR=$ROOT_DIR"
echo "[preprocess] DRIVESTUDIO_DIR=$DRIVESTUDIO_DIR"
echo "[preprocess] RAW_DIR=$RAW_DIR"
echo "[preprocess] PROCESSED_DIR=$PROCESSED_DIR"
echo "[preprocess] SPLIT=$SPLIT"
echo "[preprocess] SCENE_IDS=$SCENE_IDS"
echo "[preprocess] WORKERS=$WORKERS"
echo "[preprocess] PROCESS_KEYS=$PROCESS_KEYS"

mkdir -p "$RAW_DIR" "$PROCESSED_DIR"

PYTHONPATH="$PYTHONPATH_DIR" \
  "$PYTHON_BIN" "$DRIVESTUDIO_DIR/datasets/preprocess.py" \
  --data_root "$RAW_DIR" \
  --target_dir "$PROCESSED_DIR" \
  --dataset waymo \
  --split "$SPLIT" \
  --scene_ids ${SCENE_IDS} \
  --workers "$WORKERS" \
  --process_keys ${PROCESS_KEYS}
