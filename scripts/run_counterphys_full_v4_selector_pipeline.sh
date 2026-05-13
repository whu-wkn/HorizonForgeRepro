#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/lizhicheng/wkn/HorizonForgeRepro"
SRC_JSON="${ROOT}/work_dirs/counterphys_womd_validation_intervention_v1/samples_pseudo_gt_v4_strict_unaffected.jsonl"
TRAIN_JSON="${ROOT}/work_dirs/counterphys_womd_validation_intervention_v1/samples_pseudo_gt_v4_strict_unaffected_grouped_train.jsonl"
VAL_JSON="${ROOT}/work_dirs/counterphys_womd_validation_intervention_v1/samples_pseudo_gt_v4_strict_unaffected_grouped_val.jsonl"
OUT_DIR="${ROOT}/work_dirs/counterphys_affected_agent_selector_womd_full_v4_grouped"

while [ ! -s "${SRC_JSON}" ] || [ ! -s "${SRC_JSON}.summary.json" ]; do
  echo "$(date -u +%F_%T) waiting_for_full_v4_jsonl"
  sleep 60
done

cd "${ROOT}"
PYTHONPATH="${ROOT}/src" python -m horizonforge_repro.run.split_counterphys_jsonl_grouped \
  --in_jsonl "${SRC_JSON}" \
  --train_out "${TRAIN_JSON}" \
  --val_out "${VAL_JSON}"

PYTHONPATH="${ROOT}/src" python -m horizonforge_repro.run.train_counterphys_affected_agent_selector \
  --train_jsonls "${TRAIN_JSON}" \
  --val_jsonls "${VAL_JSON}" \
  --out_dir "${OUT_DIR}" \
  --epochs 6 \
  --batch_size 256 \
  --lr 5e-4 \
  --seed 42
