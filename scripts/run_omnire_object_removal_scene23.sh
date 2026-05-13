#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training}"
CKPT="${CKPT:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth}"
REMOVE_INSTANCE_ID="${REMOVE_INSTANCE_ID:-3}"
TRAJ_TYPE="${TRAJ_TYPE:-front_center_interp}"
TARGET_FRAMES="${TARGET_FRAMES:-60}"
FPS="${FPS:-24}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/object_remove_i${REMOVE_INSTANCE_ID}_v1}"

echo "[remove] CKPT=$CKPT"
echo "[remove] REMOVE_INSTANCE_ID=$REMOVE_INSTANCE_ID"
echo "[remove] OUT_DIR=$OUT_DIR"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.render_omnire_mesh_replacement \
  --drivestudio_dir "$DRIVESTUDIO_DIR" \
  --ckpt "$CKPT" \
  --mode remove \
  --replace_instance_id "$REMOVE_INSTANCE_ID" \
  --out_dir "$OUT_DIR" \
  --traj_type "$TRAJ_TYPE" \
  --target_frames "$TARGET_FRAMES" \
  --fps "$FPS" \
  --original_mp4 "original.mp4" \
  --replaced_mp4 "removed.mp4" \
  --compare_mp4 "compare.mp4" \
  --mesh_only_mp4 "removed_only.mp4" \
  --opts "data.data_root=$DATA_ROOT"
