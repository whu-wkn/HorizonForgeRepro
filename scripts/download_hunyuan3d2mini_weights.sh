#!/usr/bin/env bash
set -euo pipefail

ARIA2C_BIN="${ARIA2C_BIN:-/usr/bin/aria2c}"
CURL_BIN="${CURL_BIN:-curl}"
CACHE_ROOT="${CACHE_ROOT:-/home/lizhicheng/.cache/hy3dgen/tencent/Hunyuan3D-2mini}"

DIT_DIR="$CACHE_ROOT/hunyuan3d-dit-v2-mini"
VAE_DIR="$CACHE_ROOT/hunyuan3d-vae-v2-mini"

DIT_URL="https://huggingface.co/tencent/Hunyuan3D-2mini/resolve/main/hunyuan3d-dit-v2-mini/model.fp16.safetensors"
DIT_CFG_URL="https://huggingface.co/tencent/Hunyuan3D-2mini/resolve/main/hunyuan3d-dit-v2-mini/config.yaml"
VAE_URL="https://huggingface.co/tencent/Hunyuan3D-2mini/resolve/main/hunyuan3d-vae-v2-mini/model.fp16.safetensors"
VAE_CFG_URL="https://huggingface.co/tencent/Hunyuan3D-2mini/resolve/main/hunyuan3d-vae-v2-mini/config.yaml"

mkdir -p "$DIT_DIR" "$VAE_DIR"

if [[ ! -f "$DIT_DIR/config.yaml" ]]; then
  "$CURL_BIN" -L "$DIT_CFG_URL" -o "$DIT_DIR/config.yaml"
fi

if [[ ! -f "$VAE_DIR/config.yaml" ]]; then
  "$CURL_BIN" -L "$VAE_CFG_URL" -o "$VAE_DIR/config.yaml"
fi

"$ARIA2C_BIN" \
  -c \
  -x "${DIT_CONNECTIONS:-16}" \
  -s "${DIT_SPLITS:-16}" \
  -k 1M \
  --summary-interval=60 \
  -d "$DIT_DIR" \
  -o model.fp16.safetensors \
  "$DIT_URL"

"$ARIA2C_BIN" \
  -c \
  -x "${VAE_CONNECTIONS:-8}" \
  -s "${VAE_SPLITS:-8}" \
  -k 1M \
  --summary-interval=60 \
  -d "$VAE_DIR" \
  -o model.fp16.safetensors \
  "$VAE_URL"
