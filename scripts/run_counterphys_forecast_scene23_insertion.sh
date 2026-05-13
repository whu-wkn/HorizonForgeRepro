#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training}"
CKPT="${CKPT:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth}"
PROTOCOL_JSON="${PROTOCOL_JSON:-$ROOT_DIR/examples/counterphys_scene23_insertion_sparse_control.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/counterphys_forecast_scene23_insertion_v1}"
FORECAST_FORCE_CPU="${FORECAST_FORCE_CPU:-0}"

echo "[forecast] CKPT=$CKPT"
echo "[forecast] PROTOCOL_JSON=$PROTOCOL_JSON"
echo "[forecast] OUT_DIR=$OUT_DIR"
echo "[forecast] FORECAST_FORCE_CPU=$FORECAST_FORCE_CPU"

EXTRA_ENV=()
if [[ "$FORECAST_FORCE_CPU" == "1" ]]; then
  EXTRA_ENV+=(CUDA_VISIBLE_DEVICES=)
fi

env "${EXTRA_ENV[@]}" PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.forecast_counterphys_sparse_control \
  --drivestudio_dir "$DRIVESTUDIO_DIR" \
  --ckpt "$CKPT" \
  --protocol_json "$PROTOCOL_JSON" \
  --out_dir "$OUT_DIR" \
  --opts "data.data_root=$DATA_ROOT"
