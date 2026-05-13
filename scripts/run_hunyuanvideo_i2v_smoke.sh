#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/lizhicheng/wkn/HorizonForgeRepro/third_party/HunyuanVideo-I2V}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
IMAGE_PATH="${IMAGE_PATH:-/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuanvideo_inputs/mesh_insert_anchor1_pix2gestalt_texgen_frame000.png}"
PROMPT="${PROMPT:-A realistic urban driving scene. A small white sedan moves naturally through the intersection while the camera remains stable.}"
SAVE_ROOT="${SAVE_ROOT:-/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuanvideo_i2v_smoke}"
INFER_STEPS="${INFER_STEPS:-30}"
VIDEO_LENGTH="${VIDEO_LENGTH:-65}"
SEED="${SEED:-0}"
EMBEDDED_CFG_SCALE="${EMBEDDED_CFG_SCALE:-6.0}"
FLOW_SHIFT="${FLOW_SHIFT:-7.0}"

if [[ $# -ge 1 ]]; then
  IMAGE_PATH="$1"
fi

if [[ $# -ge 2 ]]; then
  PROMPT="$2"
fi

mkdir -p "$SAVE_ROOT"

cd "$ROOT"
"$PYTHON_BIN" sample_image2video.py \
  --model HYVideo-T/2 \
  --prompt "$PROMPT" \
  --i2v-mode \
  --i2v-image-path "$IMAGE_PATH" \
  --i2v-resolution 720p \
  --i2v-stability \
  --infer-steps "$INFER_STEPS" \
  --video-length "$VIDEO_LENGTH" \
  --flow-reverse \
  --flow-shift "$FLOW_SHIFT" \
  --seed "$SEED" \
  --embedded-cfg-scale "$EMBEDDED_CFG_SCALE" \
  --use-cpu-offload \
  --save-path "$SAVE_ROOT"
