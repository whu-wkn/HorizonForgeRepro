#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

SCENE_DIR="${SCENE_DIR:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training/023}"
OUT_JSON="${OUT_JSON:-$ROOT_DIR/work_dirs/counterphys_interactions_scene23_v1/samples.json}"
HISTORY_FRAMES="${HISTORY_FRAMES:-20}"
FUTURE_FRAMES="${FUTURE_FRAMES:-30}"
STRIDE="${STRIDE:-5}"
NEIGHBOR_TOP_K="${NEIGHBOR_TOP_K:-8}"
MIN_OVERLAP_FRAMES="${MIN_OVERLAP_FRAMES:-20}"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.export_waymo_interaction_dataset \
  --scene_dir "$SCENE_DIR" \
  --out_json "$OUT_JSON" \
  --history_frames "$HISTORY_FRAMES" \
  --future_frames "$FUTURE_FRAMES" \
  --stride "$STRIDE" \
  --neighbor_top_k "$NEIGHBOR_TOP_K" \
  --min_overlap_frames "$MIN_OVERLAP_FRAMES"
