#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

FORECAST_JSON="${FORECAST_JSON:-${ROOT}/work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/forecast_visible_target_wayformer_epoch054_fixed_cpu_nocuda.json}"
INTERSIM_ROOT="${INTERSIM_ROOT:-${ROOT}/third_party/InterSim}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/work_dirs/counterphys_intersim_integration_v1}"

cd "${ROOT}"
python -m horizonforge_repro.run.inspect_counterphys_intersim_candidate \
  --forecast-json "${FORECAST_JSON}" \
  --intersim-root "${INTERSIM_ROOT}" \
  --output-dir "${OUTPUT_DIR}"
