#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

SCENE_DIR="${SCENE_DIR:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training/023}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/scene23_vehicle_asset_bank_v1}"
SAM_CKPT="${SAM_CKPT:-$ROOT_DIR/third_party/pix2gestalt/ckpt/sam_vit_b.pth}"
SAM_DEVICE="${SAM_DEVICE:-cuda:0}"
SAM_MODEL_TYPE="${SAM_MODEL_TYPE:-vit_b}"

INSTANCE_IDS="${INSTANCE_IDS:-}"
MAX_INSTANCES="${MAX_INSTANCES:-}"
MIN_CLIP_RATIO="${MIN_CLIP_RATIO:-0.9}"
MAX_DISTANCE="${MAX_DISTANCE:-35.0}"
MIN_AREA_RATIO="${MIN_AREA_RATIO:-0.0009}"
CROP_PADDING="${CROP_PADDING:-0.12}"
CONTACT_SHEET_LIMIT="${CONTACT_SHEET_LIMIT:-69}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SKIP_SAM="${SKIP_SAM:-0}"

GENERATE_MESH="${GENERATE_MESH:-0}"
MESH_LIMIT="${MESH_LIMIT:-0}"
HUNYUAN3D_DIR="${HUNYUAN3D_DIR:-$ROOT_DIR/third_party/Hunyuan3D-2}"
HUNYUAN_MODEL_PATH="${HUNYUAN_MODEL_PATH:-tencent/Hunyuan3D-2}"
HUNYUAN_SUBFOLDER="${HUNYUAN_SUBFOLDER:-hunyuan3d-dit-v2-0}"
HUNYUAN_VARIANT="${HUNYUAN_VARIANT:-fp16}"
HUNYUAN_DEVICE="${HUNYUAN_DEVICE:-cuda:0}"
SEED="${SEED:-12345}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
OCTREE_RESOLUTION="${OCTREE_RESOLUTION:-380}"
NUM_CHUNKS="${NUM_CHUNKS:-20000}"
PREPROCESS_MODE="${PREPROCESS_MODE:-square_foreground}"
FOREGROUND_SCALE="${FOREGROUND_SCALE:-0.82}"
RUN_REMBG="${RUN_REMBG:-0}"
RUN_TEXGEN="${RUN_TEXGEN:-1}"
TEXGEN_MODEL_PATH="${TEXGEN_MODEL_PATH:-tencent/Hunyuan3D-2}"
TEXGEN_SUBFOLDER="${TEXGEN_SUBFOLDER:-hunyuan3d-paint-v2-0}"
TEXGEN_DEVICE="${TEXGEN_DEVICE:-$HUNYUAN_DEVICE}"

CMD=(
  "$PYTHON_BIN" -m horizonforge_repro.run.build_scene_vehicle_mesh_bank
  --scene_dir "$SCENE_DIR"
  --out_dir "$OUT_DIR"
  --sam_ckpt "$SAM_CKPT"
  --sam_model_type "$SAM_MODEL_TYPE"
  --sam_device "$SAM_DEVICE"
  --min_clip_ratio "$MIN_CLIP_RATIO"
  --max_distance "$MAX_DISTANCE"
  --min_area_ratio "$MIN_AREA_RATIO"
  --crop_padding "$CROP_PADDING"
  --contact_sheet_limit "$CONTACT_SHEET_LIMIT"
  --python_bin "$PYTHON_BIN"
  --src_dir "$SRC_DIR"
  --hunyuan3d_dir "$HUNYUAN3D_DIR"
  --hunyuan_model_path "$HUNYUAN_MODEL_PATH"
  --hunyuan_subfolder "$HUNYUAN_SUBFOLDER"
  --hunyuan_variant "$HUNYUAN_VARIANT"
  --hunyuan_device "$HUNYUAN_DEVICE"
  --seed "$SEED"
  --num_inference_steps "$NUM_INFERENCE_STEPS"
  --octree_resolution "$OCTREE_RESOLUTION"
  --num_chunks "$NUM_CHUNKS"
  --preprocess_mode "$PREPROCESS_MODE"
  --foreground_scale "$FOREGROUND_SCALE"
  --texgen_model_path "$TEXGEN_MODEL_PATH"
  --texgen_subfolder "$TEXGEN_SUBFOLDER"
  --texgen_device "$TEXGEN_DEVICE"
)

if [[ -n "$INSTANCE_IDS" ]]; then
  CMD+=(--instance_ids "$INSTANCE_IDS")
fi

if [[ -n "$MAX_INSTANCES" ]]; then
  CMD+=(--max_instances "$MAX_INSTANCES")
fi

if [[ "$SKIP_EXISTING" == "1" ]]; then
  CMD+=(--skip_existing)
fi

if [[ "$SKIP_SAM" == "1" ]]; then
  CMD+=(--skip_sam)
fi

if [[ "$GENERATE_MESH" == "1" ]]; then
  CMD+=(--generate_mesh --mesh_limit "$MESH_LIMIT")
fi

if [[ "$RUN_REMBG" == "1" ]]; then
  CMD+=(--run_rembg)
fi

if [[ "$RUN_TEXGEN" == "1" ]]; then
  CMD+=(--run_texgen)
fi

echo "[scene23-asset-bank] SCENE_DIR=$SCENE_DIR"
echo "[scene23-asset-bank] OUT_DIR=$OUT_DIR"
echo "[scene23-asset-bank] INSTANCE_IDS=${INSTANCE_IDS:-all}"
echo "[scene23-asset-bank] MAX_INSTANCES=${MAX_INSTANCES:-all}"
echo "[scene23-asset-bank] GENERATE_MESH=$GENERATE_MESH MESH_LIMIT=$MESH_LIMIT"

PYTHONPATH="$SRC_DIR" "${CMD[@]}"
