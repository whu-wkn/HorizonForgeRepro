#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"
HY3DGEN_MODELS="${HY3DGEN_MODELS:-$HOME/.cache/hy3dgen}"

HUNYUAN3D_DIR="${HUNYUAN3D_DIR:-$ROOT_DIR/third_party/Hunyuan3D-2}"
INPUT_IMAGE="${INPUT_IMAGE:-$ROOT_DIR/work_dirs/mesh_harvest_instance144_pix2gestalt_sam_autovae/pix2gestalt/recon_00.png}"
INPUT_MESH="${INPUT_MESH:-}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/hunyuan_instance144_full_textured}"
MODEL_PATH="${MODEL_PATH:-tencent/Hunyuan3D-2}"
SUBFOLDER="${SUBFOLDER:-hunyuan3d-dit-v2-0}"
VARIANT="${VARIANT:-fp16}"
DEVICE="${DEVICE:-cuda}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
OCTREE_RESOLUTION="${OCTREE_RESOLUTION:-380}"
NUM_CHUNKS="${NUM_CHUNKS:-20000}"
RUN_TEXGEN="${RUN_TEXGEN:-1}"
TEXGEN_MODEL_PATH="${TEXGEN_MODEL_PATH:-tencent/Hunyuan3D-2}"
TEXGEN_SUBFOLDER="${TEXGEN_SUBFOLDER:-hunyuan3d-paint-v2-0}"
TEXGEN_DEVICE="${TEXGEN_DEVICE:-$DEVICE}"
MESH_FILENAME="${MESH_FILENAME:-instance144_full_textured.glb}"

CMD=(
  "$PYTHON_BIN" -m horizonforge_repro.run.generate_mesh_with_hunyuan3d
  --hunyuan3d_dir "$HUNYUAN3D_DIR"
  --input_image "$INPUT_IMAGE"
  --out_dir "$OUT_DIR"
  --model_path "$MODEL_PATH"
  --subfolder "$SUBFOLDER"
  --variant "$VARIANT"
  --device "$DEVICE"
  --num_inference_steps "$NUM_INFERENCE_STEPS"
  --octree_resolution "$OCTREE_RESOLUTION"
  --num_chunks "$NUM_CHUNKS"
  --mesh_filename "$MESH_FILENAME"
)

if [[ "$RUN_TEXGEN" == "1" ]]; then
  CMD+=(
    --run_texgen
    --texgen_model_path "$TEXGEN_MODEL_PATH"
    --texgen_subfolder "$TEXGEN_SUBFOLDER"
    --texgen_device "$TEXGEN_DEVICE"
  )
fi

if [[ -n "$INPUT_MESH" ]]; then
  CMD+=(--input_mesh "$INPUT_MESH")
fi

echo "[hunyuan-full] INPUT_IMAGE=$INPUT_IMAGE"
echo "[hunyuan-full] INPUT_MESH=$INPUT_MESH"
echo "[hunyuan-full] OUT_DIR=$OUT_DIR"
echo "[hunyuan-full] MODEL_PATH=$MODEL_PATH"
echo "[hunyuan-full] SUBFOLDER=$SUBFOLDER"
echo "[hunyuan-full] RUN_TEXGEN=$RUN_TEXGEN"
echo "[hunyuan-full] HY3DGEN_MODELS=$HY3DGEN_MODELS"

HF_HUB_DISABLE_XET=1 HY3DGEN_MODELS="$HY3DGEN_MODELS" PYTHONPATH="$SRC_DIR" "${CMD[@]}"
