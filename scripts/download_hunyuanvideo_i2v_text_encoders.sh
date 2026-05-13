#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lizhicheng/wkn/HorizonForgeRepro/third_party/HunyuanVideo-I2V/ckpts"
mkdir -p "$ROOT"
HF_BIN="${HF_BIN:-/home/lizhicheng/miniconda3/bin/hf}"

cd "$ROOT"
"$HF_BIN" download xtuner/llava-llama-3-8b-v1_1-transformers --local-dir ./text_encoder_i2v
"$HF_BIN" download openai/clip-vit-large-patch14 --local-dir ./text_encoder_2
