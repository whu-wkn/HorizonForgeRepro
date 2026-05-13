#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lizhicheng/wkn/HorizonForgeRepro/third_party/HunyuanVideo-I2V"
mkdir -p "$ROOT/ckpts"

cd "$ROOT"
HF_BIN="${HF_BIN:-/home/lizhicheng/miniconda3/bin/hf}"

"$HF_BIN" download tencent/HunyuanVideo-I2V \
  hunyuan-video-i2v-720p/transformers/mp_rank_00_model_states.pt \
  hunyuan-video-i2v-720p/vae/config.json \
  hunyuan-video-i2v-720p/vae/pytorch_model.pt \
  --local-dir ./ckpts
