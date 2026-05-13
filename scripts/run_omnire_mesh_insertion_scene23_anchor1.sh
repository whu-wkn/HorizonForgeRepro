#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training}"
CKPT="${CKPT:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth}"
MESH_PATH="${MESH_PATH:-$ROOT_DIR/work_dirs/mesh_harvest_instance144_pix2gestalt_sam_autovae/mesh/instance144_pix2gestalt_sam.glb}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_anchor1_localxneg8_ypos3_v1}"

ANCHOR_INSTANCE_ID="${ANCHOR_INSTANCE_ID:-1}"
TRAJ_TYPE="${TRAJ_TYPE:-front_center_interp}"
TARGET_FRAMES="${TARGET_FRAMES:-12}"
FPS="${FPS:-24}"
TARGET_TRIANGLES="${TARGET_TRIANGLES:-20000}"
MESH_YAW_OFFSET_DEG="${MESH_YAW_OFFSET_DEG:-0}"
MESH_SCALE_MULT="${MESH_SCALE_MULT:-1.0}"
DEPTH_EPSILON="${DEPTH_EPSILON:-0.5}"
INSERT_LOCAL_OFFSET_X="${INSERT_LOCAL_OFFSET_X:--8}"
INSERT_LOCAL_OFFSET_Y="${INSERT_LOCAL_OFFSET_Y:-3}"
INSERT_LOCAL_OFFSET_Z="${INSERT_LOCAL_OFFSET_Z:-0}"
INSERT_WORLD_OFFSET_X="${INSERT_WORLD_OFFSET_X:-0}"
INSERT_WORLD_OFFSET_Y="${INSERT_WORLD_OFFSET_Y:-0}"
INSERT_WORLD_OFFSET_Z="${INSERT_WORLD_OFFSET_Z:-0}"

echo "[insert] CKPT=$CKPT"
echo "[insert] MESH_PATH=$MESH_PATH"
echo "[insert] OUT_DIR=$OUT_DIR"
echo "[insert] ANCHOR_INSTANCE_ID=$ANCHOR_INSTANCE_ID"
echo "[insert] INSERT_LOCAL_OFFSET=($INSERT_LOCAL_OFFSET_X,$INSERT_LOCAL_OFFSET_Y,$INSERT_LOCAL_OFFSET_Z)"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.render_omnire_mesh_replacement \
  --drivestudio_dir "$DRIVESTUDIO_DIR" \
  --ckpt "$CKPT" \
  --mesh_path "$MESH_PATH" \
  --mode insert \
  --anchor_instance_id "$ANCHOR_INSTANCE_ID" \
  --insert_local_offset "$INSERT_LOCAL_OFFSET_X" "$INSERT_LOCAL_OFFSET_Y" "$INSERT_LOCAL_OFFSET_Z" \
  --insert_world_offset "$INSERT_WORLD_OFFSET_X" "$INSERT_WORLD_OFFSET_Y" "$INSERT_WORLD_OFFSET_Z" \
  --out_dir "$OUT_DIR" \
  --traj_type "$TRAJ_TYPE" \
  --target_frames "$TARGET_FRAMES" \
  --fps "$FPS" \
  --original_mp4 "original.mp4" \
  --replaced_mp4 "inserted.mp4" \
  --compare_mp4 "compare.mp4" \
  --mesh_only_mp4 "mesh_only.mp4" \
  --target_triangles "$TARGET_TRIANGLES" \
  --mesh_yaw_offset_deg "$MESH_YAW_OFFSET_DEG" \
  --mesh_scale_mult "$MESH_SCALE_MULT" \
  --depth_epsilon "$DEPTH_EPSILON" \
  --opts "data.data_root=$DATA_ROOT"
