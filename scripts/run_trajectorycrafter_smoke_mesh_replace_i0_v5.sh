#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/svd_test/bin/python}"
TRAJCRAFTER_DIR="${TRAJCRAFTER_DIR:-$ROOT_DIR/third_party/trajectorycrafter}"
HF_HOME="${HF_HOME:-$TRAJCRAFTER_DIR/.hf_cache}"
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"

MODEL_NAME="${MODEL_NAME:-$HF_HUB_CACHE/models--alibaba-pai--CogVideoX-Fun-V1.1-5b-InP/snapshots/56e4bee327a5466e4dc6fac1c0456e071e29bd5d}"
TRANSFORMER_PATH="${TRANSFORMER_PATH:-$HF_HUB_CACHE/models--TrajectoryCrafter--TrajectoryCrafter/snapshots/c175473b1972cb4728d45557c11af897adf7d056}"
UNET_PATH="${UNET_PATH:-$HF_HUB_CACHE/models--tencent--DepthCrafter/snapshots/f2207fa67e799d3cac41b0a051bb051401137a5b}"
PRE_TRAIN_PATH="${PRE_TRAIN_PATH:-$HF_HUB_CACHE/models--stabilityai--stable-video-diffusion-img2vid-xt/snapshots/9e43909513c6714f1bc78bcb44d96e733cd242aa}"
BLIP_PATH="${BLIP_PATH:-Salesforce/blip2-opt-2.7b}"

VIDEO_PATH="${VIDEO_PATH:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i0_v1/replaced.mp4}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/trajectorycrafter_smoke_mesh_replace_i0_full30k_v2}"
DEVICE="${DEVICE:-cuda:1}"
MODE="${MODE:-gradual}"
CAMERA="${CAMERA:-target}"
FPS="${FPS:-24}"
VIDEO_LENGTH="${VIDEO_LENGTH:-12}"
STRIDE="${STRIDE:-1}"
MAX_RES="${MAX_RES:-1024}"
DIFFUSION_STEPS="${DIFFUSION_STEPS:-8}"
DEPTH_STEPS="${DEPTH_STEPS:-3}"
PROMPT="${PROMPT:-A foggy urban driving scene with traffic and vehicles at an intersection.}"

echo "[trajcrafter] VIDEO_PATH=$VIDEO_PATH"
echo "[trajcrafter] OUT_DIR=$OUT_DIR"
echo "[trajcrafter] DEVICE=$DEVICE"
echo "[trajcrafter] HF_HOME=$HF_HOME"
echo "[trajcrafter] MODEL_NAME=$MODEL_NAME"
echo "[trajcrafter] TRANSFORMER_PATH=$TRANSFORMER_PATH"
echo "[trajcrafter] UNET_PATH=$UNET_PATH"
echo "[trajcrafter] PRE_TRAIN_PATH=$PRE_TRAIN_PATH"

mkdir -p "$OUT_DIR" "$HF_HOME"

cd "$TRAJCRAFTER_DIR"
HF_HOME="$HF_HOME" \
HF_HUB_CACHE="$HF_HUB_CACHE" \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
DIFFUSERS_OFFLINE=1 \
PYTHONUNBUFFERED=1 "$PYTHON_BIN" inference.py \
  --video_path "$VIDEO_PATH" \
  --out_dir "$OUT_DIR" \
  --device "$DEVICE" \
  --model_name "$MODEL_NAME" \
  --transformer_path "$TRANSFORMER_PATH" \
  --unet_path "$UNET_PATH" \
  --pre_train_path "$PRE_TRAIN_PATH" \
  --blip_path "$BLIP_PATH" \
  --fps "$FPS" \
  --video_length "$VIDEO_LENGTH" \
  --stride "$STRIDE" \
  --max_res "$MAX_RES" \
  --mode "$MODE" \
  --camera "$CAMERA" \
  --target_pose 0 0 0 0 0 \
  --prompt "$PROMPT" \
  --diffusion_inference_steps "$DIFFUSION_STEPS" \
  --depth_inference_steps "$DEPTH_STEPS"
