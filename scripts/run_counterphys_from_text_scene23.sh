#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

TEXT_PROMPT="${TEXT_PROMPT:-插入一辆白色轿车，向前直行，周围车辆让行后继续跟车。}"
PROTOCOL_JSON="${PROTOCOL_JSON:-$ROOT_DIR/work_dirs/counterphys_language_scene23_v1/protocol.json}"
BASE_PROTOCOL_JSON="${BASE_PROTOCOL_JSON:-$ROOT_DIR/examples/counterphys_scene23_insertion_sparse_control.json}"
FORECAST_FORCE_CPU="${FORECAST_FORCE_CPU:-1}"

echo "[counterphys-lang] TEXT_PROMPT=$TEXT_PROMPT"
echo "[counterphys-lang] PROTOCOL_JSON=$PROTOCOL_JSON"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.lang_to_counterphys_sparse_control \
  --text "$TEXT_PROMPT" \
  --base_protocol_json "$BASE_PROTOCOL_JSON" \
  --out_json "$PROTOCOL_JSON"

PROTOCOL_JSON="$PROTOCOL_JSON" FORECAST_FORCE_CPU="$FORECAST_FORCE_CPU" \
  bash "$ROOT_DIR/scripts/run_counterphys_forecast_scene23_insertion.sh"
bash "$ROOT_DIR/scripts/run_counterphys_render_scene23_insertion.sh"
