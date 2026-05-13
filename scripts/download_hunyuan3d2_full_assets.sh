#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-https://huggingface.co/tencent/Hunyuan3D-2/resolve/main}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/hy3dgen/tencent/Hunyuan3D-2}"
ARIA2C_BIN="${ARIA2C_BIN:-$(command -v aria2c || true)}"
CURL_BIN="${CURL_BIN:-$(command -v curl || true)}"

if [[ -z "$ARIA2C_BIN" && -z "$CURL_BIN" ]]; then
  echo "Need aria2c or curl installed." >&2
  exit 1
fi

download_file() {
  local rel="$1"
  local dst="$CACHE_ROOT/$rel"
  local url="$BASE_URL/$rel?download=true"
  mkdir -p "$(dirname "$dst")"
  if [[ -f "$dst" && -s "$dst" ]]; then
    echo "[skip] $rel"
    return 0
  fi
  echo "[download] $rel"
  if [[ -n "$ARIA2C_BIN" ]]; then
    "$ARIA2C_BIN" \
      --allow-overwrite=false \
      --auto-file-renaming=false \
      --check-certificate=true \
      --continue=true \
      --console-log-level=warn \
      --dir="$(dirname "$dst")" \
      --file-allocation=none \
      --max-connection-per-server=8 \
      --min-split-size=32M \
      --out="$(basename "$dst")" \
      --split=8 \
      "$url"
  else
    "$CURL_BIN" -L --fail --retry 5 --retry-delay 3 -C - -o "$dst" "$url"
  fi
}

FILES=(
  "hunyuan3d-dit-v2-0/config.yaml"
  "hunyuan3d-dit-v2-0/model.fp16.safetensors"
  "hunyuan3d-vae-v2-0/config.yaml"
  "hunyuan3d-vae-v2-0/model.fp16.safetensors"
  "hunyuan3d-paint-v2-0/feature_extractor/preprocessor_config.json"
  "hunyuan3d-paint-v2-0/model_index.json"
  "hunyuan3d-paint-v2-0/scheduler/scheduler_config.json"
  "hunyuan3d-paint-v2-0/text_encoder/config.json"
  "hunyuan3d-paint-v2-0/text_encoder/pytorch_model.bin"
  "hunyuan3d-paint-v2-0/tokenizer/merges.txt"
  "hunyuan3d-paint-v2-0/tokenizer/special_tokens_map.json"
  "hunyuan3d-paint-v2-0/tokenizer/tokenizer_config.json"
  "hunyuan3d-paint-v2-0/tokenizer/vocab.json"
  "hunyuan3d-paint-v2-0/unet/config.json"
  "hunyuan3d-paint-v2-0/unet/diffusion_pytorch_model.bin"
  "hunyuan3d-paint-v2-0/unet/diffusion_pytorch_model.safetensors"
  "hunyuan3d-paint-v2-0/unet/modules.py"
  "hunyuan3d-paint-v2-0/vae/config.json"
  "hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.bin"
  "hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors"
  "hunyuan3d-delight-v2-0/feature_extractor/preprocessor_config.json"
  "hunyuan3d-delight-v2-0/model_index.json"
  "hunyuan3d-delight-v2-0/scheduler/scheduler_config.json"
  "hunyuan3d-delight-v2-0/text_encoder/config.json"
  "hunyuan3d-delight-v2-0/text_encoder/model.safetensors"
  "hunyuan3d-delight-v2-0/tokenizer/merges.txt"
  "hunyuan3d-delight-v2-0/tokenizer/special_tokens_map.json"
  "hunyuan3d-delight-v2-0/tokenizer/tokenizer_config.json"
  "hunyuan3d-delight-v2-0/tokenizer/vocab.json"
  "hunyuan3d-delight-v2-0/unet/config.json"
  "hunyuan3d-delight-v2-0/unet/diffusion_pytorch_model.safetensors"
  "hunyuan3d-delight-v2-0/vae/config.json"
  "hunyuan3d-delight-v2-0/vae/diffusion_pytorch_model.safetensors"
)

echo "[hunyuan-assets] CACHE_ROOT=$CACHE_ROOT"
echo "[hunyuan-assets] FILES=${#FILES[@]}"

for rel in "${FILES[@]}"; do
  download_file "$rel"
done

echo "[hunyuan-assets] done"
