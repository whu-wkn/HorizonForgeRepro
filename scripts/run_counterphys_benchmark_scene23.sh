#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"
MANIFEST_JSON="${MANIFEST_JSON:-$ROOT_DIR/examples/counterphys_scene23_benchmark_v1.json}"
OUT_DIR="${OUT_DIR:-}"

ARGS=()
if [[ -n "$OUT_DIR" ]]; then
  ARGS+=(--out_dir "$OUT_DIR")
fi

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.run_counterphys_benchmark_scene23 \
  --manifest_json "$MANIFEST_JSON" \
  --python_bin "$PYTHON_BIN" \
  "${ARGS[@]}" \
  "$@"
