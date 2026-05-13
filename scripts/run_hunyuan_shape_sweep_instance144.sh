#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

HUNYUAN3D_DIR="${HUNYUAN3D_DIR:-$ROOT_DIR/third_party/Hunyuan3D-2}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/hunyuan_instance144_shape_sweep_v1}"
DEVICE="${DEVICE:-cuda}"
MODEL_PATH="${MODEL_PATH:-tencent/Hunyuan3D-2mini}"
SUBFOLDER="${SUBFOLDER:-hunyuan3d-dit-v2-mini}"
VARIANT="${VARIANT:-fp16}"
SEED="${SEED:-12345}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
OCTREE_RESOLUTION="${OCTREE_RESOLUTION:-380}"
NUM_CHUNKS="${NUM_CHUNKS:-20000}"

echo "[hunyuan-sweep] OUT_DIR=$OUT_DIR"
echo "[hunyuan-sweep] MODEL_PATH=$MODEL_PATH"
echo "[hunyuan-sweep] SUBFOLDER=$SUBFOLDER"
echo "[hunyuan-sweep] DEVICE=$DEVICE"

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.sweep_hunyuan_shape_candidates \
  --root_dir "$ROOT_DIR" \
  --hunyuan3d_dir "$HUNYUAN3D_DIR" \
  --out_dir "$OUT_DIR" \
  --python_bin "$PYTHON_BIN" \
  --device "$DEVICE" \
  --model_path "$MODEL_PATH" \
  --subfolder "$SUBFOLDER" \
  --variant "$VARIANT" \
  --seed "$SEED" \
  --num_inference_steps "$NUM_INFERENCE_STEPS" \
  --octree_resolution "$OCTREE_RESOLUTION" \
  --num_chunks "$NUM_CHUNKS"
