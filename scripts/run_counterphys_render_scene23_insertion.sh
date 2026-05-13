#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training}"
CKPT="${CKPT:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth}"
MESH_PATH="${MESH_PATH:-$ROOT_DIR/work_dirs/hunyuan_instance144_highres_sam_texgen_v1/instance144_highres_sam_texgen.glb}"
TEXTURE_IMAGE_PATH="${TEXTURE_IMAGE_PATH:-}"
FORECAST_JSON="${FORECAST_JSON:-$ROOT_DIR/work_dirs/counterphys_forecast_scene23_insertion_v1/forecast.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v2_follow_texgen}"

ANCHOR_INSTANCE_ID="${ANCHOR_INSTANCE_ID:-1}"
TRAJ_TYPE="${TRAJ_TYPE:-front_center_interp}"
TARGET_FRAMES="${TARGET_FRAMES:-60}"
NOVEL_TARGET_FRAMES="${NOVEL_TARGET_FRAMES:-}"
TRAJ_SLICE_START="${TRAJ_SLICE_START:-0}"
TRAJ_SLICE_END="${TRAJ_SLICE_END:--1}"
FPS="${FPS:-24}"
TARGET_TRIANGLES="${TARGET_TRIANGLES:-120000}"
MESH_PRE_ROTATE_X_DEG="${MESH_PRE_ROTATE_X_DEG:-90}"
MESH_PRE_ROTATE_Y_DEG="${MESH_PRE_ROTATE_Y_DEG:-0}"
MESH_PRE_ROTATE_Z_DEG="${MESH_PRE_ROTATE_Z_DEG:-0}"
MESH_YAW_OFFSET_DEG="${MESH_YAW_OFFSET_DEG:-180}"
MESH_SCALE_MULT="${MESH_SCALE_MULT:-1.0}"
MESH_SCALE_MODE="${MESH_SCALE_MODE:-fit}"
DEPTH_EPSILON="${DEPTH_EPSILON:-0.5}"
CONTACT_BAND_HEIGHT="${CONTACT_BAND_HEIGHT:-6}"
SHADOW_DX="${SHADOW_DX:-10}"
SHADOW_DY="${SHADOW_DY:-6}"
SHADOW_DILATE="${SHADOW_DILATE:-6}"
SHADOW_BLUR="${SHADOW_BLUR:-8}"
SHADOW_STRENGTH="${SHADOW_STRENGTH:-0.28}"
EDGE_FEATHER_RADIUS="${EDGE_FEATHER_RADIUS:-3}"
HARMONIZE_RING_INNER="${HARMONIZE_RING_INNER:-2}"
HARMONIZE_RING_OUTER="${HARMONIZE_RING_OUTER:-16}"
HARMONIZE_STRENGTH="${HARMONIZE_STRENGTH:-0.45}"
DISABLE_FORECAST_NEIGHBORS="${DISABLE_FORECAST_NEIGHBORS:-0}"

echo "[counterphys-render] CKPT=$CKPT"
echo "[counterphys-render] MESH_PATH=$MESH_PATH"
echo "[counterphys-render] FORECAST_JSON=$FORECAST_JSON"
echo "[counterphys-render] OUT_DIR=$OUT_DIR"

if [[ -n "$TEXTURE_IMAGE_PATH" ]]; then
  echo "[counterphys-render] TEXTURE_IMAGE_PATH=$TEXTURE_IMAGE_PATH"
fi

TEXTURE_ARGS=()
if [[ -n "$TEXTURE_IMAGE_PATH" ]]; then
  TEXTURE_ARGS+=(--texture_image_path "$TEXTURE_IMAGE_PATH")
fi
NEIGHBOR_ARGS=()
if [[ "$DISABLE_FORECAST_NEIGHBORS" == "1" || "$DISABLE_FORECAST_NEIGHBORS" == "true" ]]; then
  NEIGHBOR_ARGS+=(--disable_forecast_neighbors)
fi
TRAJ_ARGS=(--traj_slice_start "$TRAJ_SLICE_START" --traj_slice_end "$TRAJ_SLICE_END")
if [[ -n "$NOVEL_TARGET_FRAMES" ]]; then
  TRAJ_ARGS+=(--novel_target_frames "$NOVEL_TARGET_FRAMES")
fi

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.render_omnire_mesh_replacement \
  --drivestudio_dir "$DRIVESTUDIO_DIR" \
  --ckpt "$CKPT" \
  --mesh_path "$MESH_PATH" \
  --mode insert \
  --anchor_instance_id "$ANCHOR_INSTANCE_ID" \
  --forecast_json "$FORECAST_JSON" \
  --out_dir "$OUT_DIR" \
  --traj_type "$TRAJ_TYPE" \
  --target_frames "$TARGET_FRAMES" \
  "${TRAJ_ARGS[@]}" \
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
  --contact_band_height "$CONTACT_BAND_HEIGHT" \
  --shadow_dx "$SHADOW_DX" \
  --shadow_dy "$SHADOW_DY" \
  --shadow_dilate "$SHADOW_DILATE" \
  --shadow_blur "$SHADOW_BLUR" \
  --shadow_strength "$SHADOW_STRENGTH" \
  --edge_feather_radius "$EDGE_FEATHER_RADIUS" \
  --harmonize_ring_inner "$HARMONIZE_RING_INNER" \
  --harmonize_ring_outer "$HARMONIZE_RING_OUTER" \
  --harmonize_strength "$HARMONIZE_STRENGTH" \
  "${TEXTURE_ARGS[@]}" \
  "${NEIGHBOR_ARGS[@]}" \
  --opts "data.data_root=$DATA_ROOT"
