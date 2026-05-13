#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lizhicheng/wkn/HorizonForgeRepro"
export PYTHONPATH="$ROOT/src"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python -m horizonforge_repro.run.generate_mesh_with_hunyuan3d_mv \
  --hunyuan3d_dir "$ROOT/third_party/Hunyuan3D-2" \
  --views_json "$ROOT/work_dirs/instance144_multiview_candidates_v1/multiview_manifest.json" \
  --out_dir "$ROOT/work_dirs/hunyuan_instance144_mv_front_right_v1" \
  --model_path tencent/Hunyuan3D-2mv \
  --subfolder hunyuan3d-dit-v2-mv \
  --variant auto \
  --device cuda \
  --mesh_filename instance144_mv_front_right_v1.glb \
  --preprocess_mode square_foreground \
  --foreground_scale 0.95 \
  --run_rembg
