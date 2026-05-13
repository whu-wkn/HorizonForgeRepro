#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

SAMPLES_JSON="${SAMPLES_JSON:-$ROOT_DIR/work_dirs/counterphys_interactions_scene23_v1/samples.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/counterphys_wayformer_scene23_v1}"
EPOCHS="${EPOCHS:-8}"
BATCH_SIZE="${BATCH_SIZE:-128}"
MAX_CONTEXT_NEIGHBORS="${MAX_CONTEXT_NEIGHBORS:-6}"
DEVICE="${DEVICE:-cuda}"

echo "[wayformer-response] SAMPLES_JSON=$SAMPLES_JSON"
echo "[wayformer-response] OUT_DIR=$OUT_DIR"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" \
  "$ROOT_DIR/src/horizonforge_repro/run/train_counterphys_wayformer_response.py" \
  --samples_json "$SAMPLES_JSON" \
  --out_dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --max_context_neighbors "$MAX_CONTEXT_NEIGHBORS" \
  --device "$DEVICE"
