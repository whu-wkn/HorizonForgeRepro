#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
PYTHONPATH_DIR="${PYTHONPATH_DIR:-$DRIVESTUDIO_DIR}"

OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/work_dirs}"
PROJECT="${PROJECT:-official_omnire}"
RUN_NAME="${RUN_NAME:-scene23_full_30k}"

SCENE_IDX="${SCENE_IDX:-23}"
START_TIMESTEP="${START_TIMESTEP:-0}"
END_TIMESTEP="${END_TIMESTEP:--1}"
NUM_ITERS="${NUM_ITERS:-30000}"
PRINT_FREQ="${PRINT_FREQ:-500}"
VIS_FREQ="${VIS_FREQ:-2000}"
SAVECKPT_FREQ="${SAVECKPT_FREQ:-5000}"
PRELOAD_DEVICE="${PRELOAD_DEVICE:-cuda}"
LOAD_SKY_MASK="${LOAD_SKY_MASK:-False}"
LOAD_SMPL="${LOAD_SMPL:-False}"
DATASET_CFG="${DATASET_CFG:-waymo/3cams}"
CONFIG_FILE="${CONFIG_FILE:-$DRIVESTUDIO_DIR/configs/omnire.yaml}"

CUDA_DEVICE="${CUDA_DEVICE:-1}"

echo "============================================"
echo " OmniRe Full Training (30k iter, GPU)"
echo "============================================"
echo "[train] ROOT_DIR=$ROOT_DIR"
echo "[train] DRIVESTUDIO_DIR=$DRIVESTUDIO_DIR"
echo "[train] OUTPUT_ROOT=$OUTPUT_ROOT"
echo "[train] PROJECT=$PROJECT"
echo "[train] RUN_NAME=$RUN_NAME"
echo "[train] SCENE_IDX=$SCENE_IDX"
echo "[train] START_TIMESTEP=$START_TIMESTEP"
echo "[train] END_TIMESTEP=$END_TIMESTEP"
echo "[train] NUM_ITERS=$NUM_ITERS"
echo "[train] PRINT_FREQ=$PRINT_FREQ"
echo "[train] VIS_FREQ=$VIS_FREQ"
echo "[train] SAVECKPT_FREQ=$SAVECKPT_FREQ"
echo "[train] PRELOAD_DEVICE=$PRELOAD_DEVICE"
echo "[train] LOAD_SKY_MASK=$LOAD_SKY_MASK"
echo "[train] LOAD_SMPL=$LOAD_SMPL"
echo "[train] CUDA_DEVICE=$CUDA_DEVICE"
echo "============================================"

mkdir -p "$OUTPUT_ROOT"

cd "$DRIVESTUDIO_DIR"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" \
PYTHONPATH="$PYTHONPATH_DIR" \
  "$PYTHON_BIN" "$DRIVESTUDIO_DIR/tools/train.py" \
  --config_file "$CONFIG_FILE" \
  --output_root "$OUTPUT_ROOT" \
  --project "$PROJECT" \
  --run_name "$RUN_NAME" \
  dataset="$DATASET_CFG" \
  data.scene_idx="$SCENE_IDX" \
  data.start_timestep="$START_TIMESTEP" \
  data.end_timestep="$END_TIMESTEP" \
  data.preload_device="$PRELOAD_DEVICE" \
  data.pixel_source.load_sky_mask="$LOAD_SKY_MASK" \
  data.pixel_source.load_smpl="$LOAD_SMPL" \
  trainer.optim.num_iters="$NUM_ITERS" \
  logging.print_freq="$PRINT_FREQ" \
  logging.vis_freq="$VIS_FREQ" \
  logging.saveckpt_freq="$SAVECKPT_FREQ"
