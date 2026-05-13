#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

HUNYUAN3D_DIR="${HUNYUAN3D_DIR:-$ROOT_DIR/third_party/Hunyuan3D-2}"
INPUT_IMAGE="${INPUT_IMAGE:-$ROOT_DIR/work_dirs/instance144_best_crop/crop_rgb.png}"
MASK_IMAGE="${MASK_IMAGE:-$ROOT_DIR/work_dirs/instance144_sam_mask/sam_mask.png}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/hunyuan_instance144_highres_sam_v1}"
MODEL_PATH="${MODEL_PATH:-tencent/Hunyuan3D-2}"
SUBFOLDER="${SUBFOLDER:-hunyuan3d-dit-v2-0}"
VARIANT="${VARIANT:-fp16}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-12345}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
OCTREE_RESOLUTION="${OCTREE_RESOLUTION:-380}"
NUM_CHUNKS="${NUM_CHUNKS:-20000}"
RUN_REMBG="${RUN_REMBG:-0}"
RUN_TEXGEN="${RUN_TEXGEN:-0}"
PREPROCESS_MODE="${PREPROCESS_MODE:-square_foreground}"
FOREGROUND_SCALE="${FOREGROUND_SCALE:-0.82}"
TEXGEN_MODEL_PATH="${TEXGEN_MODEL_PATH:-tencent/Hunyuan3D-2}"
TEXGEN_SUBFOLDER="${TEXGEN_SUBFOLDER:-hunyuan3d-paint-v2-0}"
TEXGEN_DEVICE="${TEXGEN_DEVICE:-$DEVICE}"
MESH_FILENAME="${MESH_FILENAME:-instance144_highres_sam.glb}"

CMD=(
  "$PYTHON_BIN" -m horizonforge_repro.run.generate_mesh_with_hunyuan3d
  --hunyuan3d_dir "$HUNYUAN3D_DIR"
  --input_image "$INPUT_IMAGE"
  --mask_image "$MASK_IMAGE"
  --out_dir "$OUT_DIR"
  --model_path "$MODEL_PATH"
  --subfolder "$SUBFOLDER"
  --variant "$VARIANT"
  --device "$DEVICE"
  --seed "$SEED"
  --num_inference_steps "$NUM_INFERENCE_STEPS"
  --octree_resolution "$OCTREE_RESOLUTION"
  --num_chunks "$NUM_CHUNKS"
  --mesh_filename "$MESH_FILENAME"
  --preprocess_mode "$PREPROCESS_MODE"
  --foreground_scale "$FOREGROUND_SCALE"
)

if [[ "$RUN_REMBG" == "1" ]]; then
  CMD+=(--run_rembg)
fi

if [[ "$RUN_TEXGEN" == "1" ]]; then
  CMD+=(
    --run_texgen
    --texgen_model_path "$TEXGEN_MODEL_PATH"
    --texgen_subfolder "$TEXGEN_SUBFOLDER"
    --texgen_device "$TEXGEN_DEVICE"
  )
fi

echo "[hunyuan-hires-sam] INPUT_IMAGE=$INPUT_IMAGE"
echo "[hunyuan-hires-sam] MASK_IMAGE=$MASK_IMAGE"
echo "[hunyuan-hires-sam] OUT_DIR=$OUT_DIR"
echo "[hunyuan-hires-sam] PREPROCESS_MODE=$PREPROCESS_MODE"
echo "[hunyuan-hires-sam] FOREGROUND_SCALE=$FOREGROUND_SCALE"
echo "[hunyuan-hires-sam] RUN_REMBG=$RUN_REMBG"
echo "[hunyuan-hires-sam] RUN_TEXGEN=$RUN_TEXGEN"

HF_HUB_DISABLE_XET=1 PYTHONPATH="$SRC_DIR" "${CMD[@]}"
