#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training}"
CKPT="${CKPT:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth}"
MESH_PATH="${MESH_PATH:-$ROOT_DIR/work_dirs/mesh_harvest_instance144_pix2gestalt_sam_autovae/mesh/instance144_pix2gestalt_sam.glb}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i0_v1}"

REPLACE_INSTANCE_ID="${REPLACE_INSTANCE_ID:-0}"
TRAJ_TYPE="${TRAJ_TYPE:-front_center_interp}"
TARGET_FRAMES="${TARGET_FRAMES:-12}"
FPS="${FPS:-24}"
TARGET_TRIANGLES="${TARGET_TRIANGLES:-20000}"
MESH_YAW_OFFSET_DEG="${MESH_YAW_OFFSET_DEG:-0}"
MESH_SCALE_MULT="${MESH_SCALE_MULT:-1.0}"
DEPTH_EPSILON="${DEPTH_EPSILON:-0.5}"
REPLACEMENT_DIFF_THRESHOLD="${REPLACEMENT_DIFF_THRESHOLD:-8}"
REPLACEMENT_MASK_DILATE="${REPLACEMENT_MASK_DILATE:-4}"

echo "[replace] CKPT=$CKPT"
echo "[replace] MESH_PATH=$MESH_PATH"
echo "[replace] OUT_DIR=$OUT_DIR"
echo "[replace] REPLACE_INSTANCE_ID=$REPLACE_INSTANCE_ID"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.render_omnire_mesh_replacement \
  --drivestudio_dir "$DRIVESTUDIO_DIR" \
  --ckpt "$CKPT" \
  --mesh_path "$MESH_PATH" \
  --replace_instance_id "$REPLACE_INSTANCE_ID" \
  --out_dir "$OUT_DIR" \
  --traj_type "$TRAJ_TYPE" \
  --target_frames "$TARGET_FRAMES" \
  --fps "$FPS" \
  --target_triangles "$TARGET_TRIANGLES" \
  --mesh_yaw_offset_deg "$MESH_YAW_OFFSET_DEG" \
  --mesh_scale_mult "$MESH_SCALE_MULT" \
  --depth_epsilon "$DEPTH_EPSILON" \
  --replacement_diff_threshold "$REPLACEMENT_DIFF_THRESHOLD" \
  --replacement_mask_dilate "$REPLACEMENT_MASK_DILATE" \
  --opts "data.data_root=$DATA_ROOT"
