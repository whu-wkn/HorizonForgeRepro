#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

FORECAST_JSON="${FORECAST_JSON:-$ROOT_DIR/work_dirs/counterphys_forecast_scene23_insertion_midclip_v1/forecast.json}"
RESPONSE_CKPT="${RESPONSE_CKPT:-$ROOT_DIR/work_dirs/counterphys_wayformer_scene23_v1/best_wayformer_response.pt}"
OUT_JSON="${OUT_JSON:-$ROOT_DIR/work_dirs/counterphys_forecast_scene23_insertion_midclip_v1/forecast_wayformer_response.json}"
DEVICE="${DEVICE:-cuda}"
SAFE_DISTANCE_M="${SAFE_DISTANCE_M:-4.5}"

echo "[apply-wayformer-response] FORECAST_JSON=$FORECAST_JSON"
echo "[apply-wayformer-response] RESPONSE_CKPT=$RESPONSE_CKPT"
echo "[apply-wayformer-response] OUT_JSON=$OUT_JSON"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" \
  "$ROOT_DIR/src/horizonforge_repro/run/apply_counterphys_wayformer_response.py" \
  --forecast_json "$FORECAST_JSON" \
  --response_ckpt "$RESPONSE_CKPT" \
  --out_json "$OUT_JSON" \
  --device "$DEVICE" \
  --safe_distance_m "$SAFE_DISTANCE_M"
