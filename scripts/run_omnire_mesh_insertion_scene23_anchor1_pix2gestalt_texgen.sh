#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training}"
CKPT="${CKPT:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth}"
MESH_PATH="${MESH_PATH:-$ROOT_DIR/work_dirs/hunyuan_instance144_pix2gestalt_full_v2_squarefg095_s12345_texgen_v1/pix2gestalt_full_v2_squarefg095_s12345_texgen_v1.glb}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_anchor1_pix2gestalt_texgen60f_rx90_y180_fit_v1}"

ANCHOR_INSTANCE_ID="${ANCHOR_INSTANCE_ID:-1}"
TRAJ_TYPE="${TRAJ_TYPE:-front_center_interp}"
TARGET_FRAMES="${TARGET_FRAMES:-60}"
FPS="${FPS:-24}"
TARGET_TRIANGLES="${TARGET_TRIANGLES:-120000}"
MESH_PRE_ROTATE_X_DEG="${MESH_PRE_ROTATE_X_DEG:-90}"
MESH_PRE_ROTATE_Y_DEG="${MESH_PRE_ROTATE_Y_DEG:-0}"
MESH_PRE_ROTATE_Z_DEG="${MESH_PRE_ROTATE_Z_DEG:-0}"
MESH_YAW_OFFSET_DEG="${MESH_YAW_OFFSET_DEG:-180}"
MESH_SCALE_MULT="${MESH_SCALE_MULT:-1.0}"
MESH_SCALE_MODE="${MESH_SCALE_MODE:-fit}"
DEPTH_EPSILON="${DEPTH_EPSILON:-0.5}"
INSERT_LOCAL_OFFSET_X="${INSERT_LOCAL_OFFSET_X:--8}"
INSERT_LOCAL_OFFSET_Y="${INSERT_LOCAL_OFFSET_Y:-3}"
INSERT_LOCAL_OFFSET_Z="${INSERT_LOCAL_OFFSET_Z:-0}"
INSERT_WORLD_OFFSET_X="${INSERT_WORLD_OFFSET_X:-0}"
INSERT_WORLD_OFFSET_Y="${INSERT_WORLD_OFFSET_Y:-0}"
INSERT_WORLD_OFFSET_Z="${INSERT_WORLD_OFFSET_Z:-0}"

echo "[insert-preferred] CKPT=$CKPT"
echo "[insert-preferred] MESH_PATH=$MESH_PATH"
echo "[insert-preferred] OUT_DIR=$OUT_DIR"
echo "[insert-preferred] ANCHOR_INSTANCE_ID=$ANCHOR_INSTANCE_ID"
echo "[insert-preferred] INSERT_LOCAL_OFFSET=($INSERT_LOCAL_OFFSET_X,$INSERT_LOCAL_OFFSET_Y,$INSERT_LOCAL_OFFSET_Z)"
echo "[insert-preferred] MESH_PRE_ROTATE_XYZ_DEG=($MESH_PRE_ROTATE_X_DEG,$MESH_PRE_ROTATE_Y_DEG,$MESH_PRE_ROTATE_Z_DEG)"
echo "[insert-preferred] MESH_YAW_OFFSET_DEG=$MESH_YAW_OFFSET_DEG"
echo "[insert-preferred] MESH_SCALE_MODE=$MESH_SCALE_MODE"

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
  --mesh_pre_rotate_xyz_deg "$MESH_PRE_ROTATE_X_DEG" "$MESH_PRE_ROTATE_Y_DEG" "$MESH_PRE_ROTATE_Z_DEG" \
  --mesh_yaw_offset_deg "$MESH_YAW_OFFSET_DEG" \
  --mesh_scale_mult "$MESH_SCALE_MULT" \
  --mesh_scale_mode "$MESH_SCALE_MODE" \
  --depth_epsilon "$DEPTH_EPSILON" \
  --opts "data.data_root=$DATA_ROOT"
