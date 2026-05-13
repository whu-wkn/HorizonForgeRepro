#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

INPUT_IMAGE="${INPUT_IMAGE:-}"
VISIBLE_MASK="${VISIBLE_MASK:-}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/mesh_harvest}"

AUTO_CROP="${AUTO_CROP:-1}"
CROP_PADDING="${CROP_PADDING:-0.15}"
SKIP_PIX2GESTALT="${SKIP_PIX2GESTALT:-0}"
STOP_AFTER_CROP="${STOP_AFTER_CROP:-0}"
STOP_AFTER_PIX2GESTALT="${STOP_AFTER_PIX2GESTALT:-0}"

PIX2GESTALT_DIR="${PIX2GESTALT_DIR:-$ROOT_DIR/third_party/pix2gestalt}"
PIX2GESTALT_CONFIG="${PIX2GESTALT_CONFIG:-$ROOT_DIR/third_party/pix2gestalt/pix2gestalt/configs/sd-finetune-pix2gestalt-c_concat-256.yaml}"
PIX2GESTALT_CKPT="${PIX2GESTALT_CKPT:-$ROOT_DIR/third_party/pix2gestalt/ckpt/epoch=000005.ckpt}"
PIX2GESTALT_DEVICE="${PIX2GESTALT_DEVICE:-cuda:0}"
PIX2GESTALT_GUIDANCE_SCALE="${PIX2GESTALT_GUIDANCE_SCALE:-2.0}"
PIX2GESTALT_SAMPLES="${PIX2GESTALT_SAMPLES:-4}"
PIX2GESTALT_STEPS="${PIX2GESTALT_STEPS:-200}"
PIX2GESTALT_CHOICE="${PIX2GESTALT_CHOICE:-0}"
CLIP_VITL14_PATH="${CLIP_VITL14_PATH:-$HOME/.cache/clip/ViT-L-14.pt}"

HUNYUAN3D_DIR="${HUNYUAN3D_DIR:-$ROOT_DIR/third_party/Hunyuan3D-2}"
HUNYUAN_MODEL_PATH="${HUNYUAN_MODEL_PATH:-tencent/Hunyuan3D-2mini}"
HUNYUAN_SUBFOLDER="${HUNYUAN_SUBFOLDER:-hunyuan3d-dit-v2-mini}"
HUNYUAN_EXTRA_VAE_MODEL_PATH="${HUNYUAN_EXTRA_VAE_MODEL_PATH:-}"
HUNYUAN_EXTRA_VAE_SUBFOLDER="${HUNYUAN_EXTRA_VAE_SUBFOLDER:-}"
HUNYUAN_EXTRA_VAE_VARIANT="${HUNYUAN_EXTRA_VAE_VARIANT:-}"
HUNYUAN_VARIANT="${HUNYUAN_VARIANT:-fp16}"
HUNYUAN_DEVICE="${HUNYUAN_DEVICE:-cuda}"
HUNYUAN_RUN_REMBG="${HUNYUAN_RUN_REMBG:-0}"
HUNYUAN_SEED="${HUNYUAN_SEED:-12345}"
HUNYUAN_NUM_INFERENCE_STEPS="${HUNYUAN_NUM_INFERENCE_STEPS:-50}"
HUNYUAN_OCTREE_RESOLUTION="${HUNYUAN_OCTREE_RESOLUTION:-380}"
HUNYUAN_NUM_CHUNKS="${HUNYUAN_NUM_CHUNKS:-20000}"
HUNYUAN_RUN_TEXGEN="${HUNYUAN_RUN_TEXGEN:-0}"
HUNYUAN_TEXGEN_MODEL_PATH="${HUNYUAN_TEXGEN_MODEL_PATH:-}"
HUNYUAN_TEXGEN_SUBFOLDER="${HUNYUAN_TEXGEN_SUBFOLDER:-hunyuan3d-paint-v2-0}"
HUNYUAN_TEXGEN_DEVICE="${HUNYUAN_TEXGEN_DEVICE:-}"
MESH_FILENAME="${MESH_FILENAME:-mesh.glb}"

if [[ -z "$INPUT_IMAGE" || -z "$VISIBLE_MASK" ]]; then
  echo "Set INPUT_IMAGE and VISIBLE_MASK before running this script." >&2
  exit 1
fi

CMD=(
  "$PYTHON_BIN" -m horizonforge_repro.run.harvest_vehicle_mesh
  --input_image "$INPUT_IMAGE"
  --visible_mask "$VISIBLE_MASK"
  --out_dir "$OUT_DIR"
  --crop_padding "$CROP_PADDING"
  --hunyuan3d_dir "$HUNYUAN3D_DIR"
  --hunyuan_model_path "$HUNYUAN_MODEL_PATH"
  --hunyuan_subfolder "$HUNYUAN_SUBFOLDER"
  --hunyuan_variant "$HUNYUAN_VARIANT"
  --hunyuan_device "$HUNYUAN_DEVICE"
  --hunyuan_seed "$HUNYUAN_SEED"
  --hunyuan_num_inference_steps "$HUNYUAN_NUM_INFERENCE_STEPS"
  --hunyuan_octree_resolution "$HUNYUAN_OCTREE_RESOLUTION"
  --hunyuan_num_chunks "$HUNYUAN_NUM_CHUNKS"
  --mesh_filename "$MESH_FILENAME"
)

if [[ "$AUTO_CROP" == "1" ]]; then
  CMD+=(--auto_crop)
fi

if [[ "$SKIP_PIX2GESTALT" == "1" ]]; then
  CMD+=(--skip_pix2gestalt)
else
  CMD+=(
    --pix2gestalt_dir "$PIX2GESTALT_DIR"
    --pix2gestalt_config "$PIX2GESTALT_CONFIG"
    --pix2gestalt_ckpt "$PIX2GESTALT_CKPT"
    --pix2gestalt_device "$PIX2GESTALT_DEVICE"
    --pix2gestalt_guidance_scale "$PIX2GESTALT_GUIDANCE_SCALE"
    --pix2gestalt_samples "$PIX2GESTALT_SAMPLES"
    --pix2gestalt_steps "$PIX2GESTALT_STEPS"
    --pix2gestalt_choice "$PIX2GESTALT_CHOICE"
  )
fi

if [[ "$STOP_AFTER_CROP" == "1" ]]; then
  CMD+=(--stop_after_crop)
fi

if [[ "$STOP_AFTER_PIX2GESTALT" == "1" ]]; then
  CMD+=(--stop_after_pix2gestalt)
fi

echo "[mesh] INPUT_IMAGE=$INPUT_IMAGE"
echo "[mesh] VISIBLE_MASK=$VISIBLE_MASK"
echo "[mesh] OUT_DIR=$OUT_DIR"
echo "[mesh] SKIP_PIX2GESTALT=$SKIP_PIX2GESTALT"
echo "[mesh] STOP_AFTER_CROP=$STOP_AFTER_CROP"
echo "[mesh] STOP_AFTER_PIX2GESTALT=$STOP_AFTER_PIX2GESTALT"
echo "[mesh] HUNYUAN3D_DIR=$HUNYUAN3D_DIR"
echo "[mesh] HUNYUAN_MODEL_PATH=$HUNYUAN_MODEL_PATH"
echo "[mesh] HUNYUAN_SUBFOLDER=$HUNYUAN_SUBFOLDER"
echo "[mesh] HUNYUAN_RUN_REMBG=$HUNYUAN_RUN_REMBG"
echo "[mesh] HUNYUAN_RUN_TEXGEN=$HUNYUAN_RUN_TEXGEN"

if [[ "$SKIP_PIX2GESTALT" != "1" && ! -f "$CLIP_VITL14_PATH" ]]; then
  echo "[mesh] note: missing CLIP weight at $CLIP_VITL14_PATH" >&2
  echo "[mesh] tip: run scripts/download_clip_vitl14.sh to avoid a slow implicit download." >&2
fi

if [[ -n "$HUNYUAN_EXTRA_VAE_MODEL_PATH" ]]; then
  CMD+=(--hunyuan_extra_vae_model_path "$HUNYUAN_EXTRA_VAE_MODEL_PATH")
fi

if [[ -n "$HUNYUAN_EXTRA_VAE_SUBFOLDER" ]]; then
  CMD+=(--hunyuan_extra_vae_subfolder "$HUNYUAN_EXTRA_VAE_SUBFOLDER")
fi

if [[ -n "$HUNYUAN_EXTRA_VAE_VARIANT" ]]; then
  CMD+=(--hunyuan_extra_vae_variant "$HUNYUAN_EXTRA_VAE_VARIANT")
fi

if [[ "$HUNYUAN_RUN_REMBG" == "1" ]]; then
  CMD+=(--hunyuan_run_rembg)
fi

if [[ "$HUNYUAN_RUN_TEXGEN" == "1" ]]; then
  CMD+=(--hunyuan_run_texgen)
fi

if [[ -n "$HUNYUAN_TEXGEN_MODEL_PATH" ]]; then
  CMD+=(--hunyuan_texgen_model_path "$HUNYUAN_TEXGEN_MODEL_PATH")
fi

if [[ -n "$HUNYUAN_TEXGEN_SUBFOLDER" ]]; then
  CMD+=(--hunyuan_texgen_subfolder "$HUNYUAN_TEXGEN_SUBFOLDER")
fi

if [[ -n "$HUNYUAN_TEXGEN_DEVICE" ]]; then
  CMD+=(--hunyuan_texgen_device "$HUNYUAN_TEXGEN_DEVICE")
fi

PYTHONPATH="$SRC_DIR" "${CMD[@]}"
