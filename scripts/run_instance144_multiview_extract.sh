#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lizhicheng/wkn/HorizonForgeRepro"
SCENE_DIR="$ROOT/third_party/drivestudio/data/waymo/processed/training/023"
OUT_DIR="$ROOT/work_dirs/instance144_multiview_candidates_v1"

export PYTHONPATH="$ROOT/src"

python -m horizonforge_repro.run.extract_waymo_instance_multiview \
  --scene_dir "$SCENE_DIR" \
  --instance_id 144 \
  --out_dir "$OUT_DIR" \
  --target_views front,right,back,left \
  --allow_partial \
  --max_angle_error_deg 35 \
  --crop_padding 0.12 \
  --min_area 1500 \
  --min_clip_ratio 0.7
