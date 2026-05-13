#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

FORECAST_JSON="${FORECAST_JSON:-${ROOT}/work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/forecast_visible_target_wayformer_epoch054_fixed_cpu_nocuda.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/work_dirs/counterphys_intersim_lite_turn_left_v1}"
OUTPUT_JSON="${OUTPUT_JSON:-${OUTPUT_DIR}/forecast_intersim_lite.json}"
PREVIEW_PNG="${PREVIEW_PNG:-${OUTPUT_DIR}/trajectory_preview_intersim_lite.png}"

cd "${ROOT}"
python -m horizonforge_repro.run.apply_counterphys_intersim_lite_response \
  --forecast-json "${FORECAST_JSON}" \
  --output-json "${OUTPUT_JSON}" \
  --preview-png "${PREVIEW_PNG}" \
  --influence-distance-m "${INFLUENCE_DISTANCE_M:-8.0}" \
  --brake-frames "${BRAKE_FRAMES:-8}" \
  --stop-margin-frames "${STOP_MARGIN_FRAMES:-4}" \
  --hold-frames "${HOLD_FRAMES:-12}" \
  --resume-speedup "${RESUME_SPEEDUP:-1.35}"
