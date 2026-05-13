#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

SAMPLES_JSON="${SAMPLES_JSON:-$ROOT_DIR/work_dirs/counterphys_interactions_scene23_v1/samples.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/counterphys_wayformer_official_scene23_v1}"
EPOCHS="${EPOCHS:-4}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-1e-4}"
DEVICE="${DEVICE:-cuda}"
SAVE_EVERY_EPOCH="${SAVE_EVERY_EPOCH:-1}"

echo "[counterphys-wayformer-official] SAMPLES_JSON=$SAMPLES_JSON"
echo "[counterphys-wayformer-official] OUT_DIR=$OUT_DIR"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.train_counterphys_wayformer_official \
  --samples_json "$SAMPLES_JSON" \
  --out_dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR" \
  --device "$DEVICE" \
  $( [ "$SAVE_EVERY_EPOCH" = "1" ] && printf '%s' "--save_every_epoch" )
