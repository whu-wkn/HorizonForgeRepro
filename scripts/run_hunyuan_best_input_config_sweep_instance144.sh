#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
HUNYUAN3D_DIR="${HUNYUAN3D_DIR:-$ROOT_DIR/third_party/Hunyuan3D-2}"
INPUT_IMAGE="${INPUT_IMAGE:-$ROOT_DIR/work_dirs/instance144_best_crop/crop_rgb.png}"
MASK_IMAGE="${MASK_IMAGE:-$ROOT_DIR/work_dirs/instance144_best_crop/crop_grabcut_mask.png}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/hunyuan_instance144_best_input_config_sweep_v1}"
DEVICE="${DEVICE:-cuda}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
OCTREE_RESOLUTION="${OCTREE_RESOLUTION:-380}"
NUM_CHUNKS="${NUM_CHUNKS:-20000}"

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" -m horizonforge_repro.run.sweep_hunyuan_best_input_configs \
  --hunyuan3d_dir "$HUNYUAN3D_DIR" \
  --input_image "$INPUT_IMAGE" \
  --mask_image "$MASK_IMAGE" \
  --out_dir "$OUT_DIR" \
  --device "$DEVICE" \
  --num_inference_steps "$NUM_INFERENCE_STEPS" \
  --octree_resolution "$OCTREE_RESOLUTION" \
  --num_chunks "$NUM_CHUNKS" \
  "$@"
