#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lizhicheng/wkn/HorizonForgeRepro"
SRC_JSON="${ROOT}/work_dirs/counterphys_womd_validation_intervention_v1/samples_pseudo_gt_v4_strict_unaffected.jsonl"
OUT_DIR="${ROOT}/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4"

while [ ! -s "${SRC_JSON}" ] || [ ! -s "${SRC_JSON}.summary.json" ]; do
  echo "$(date -u +%F_%T) waiting_for_full_v4_jsonl"
  sleep 60
done

cd "${ROOT}"
PYTHONPATH="${ROOT}/src" python -m horizonforge_repro.run.train_counterphys_joint_scene_model \
  --samples_jsons "${SRC_JSON}" \
  --out_dir "${OUT_DIR}" \
  --epochs 6 \
  --batch_size 64 \
  --lr 1e-3 \
  --val_ratio 0.2 \
  --seed 42 \
  --affected_weight 2.0 \
  --changed_weight 4.0
