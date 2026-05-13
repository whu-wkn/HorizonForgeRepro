#!/usr/bin/env bash
set -euo pipefail

CACHE_ROOT="/home/lizhicheng/.cache/hy3dgen/tencent/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv"
mkdir -p "$CACHE_ROOT"

cd "$CACHE_ROOT"
aria2c -x 16 -s 16 -k 1M -c \
  -o model.fp16.safetensors \
  'https://huggingface.co/tencent/Hunyuan3D-2mv/resolve/main/hunyuan3d-dit-v2-mv/model.fp16.safetensors?download=1'
