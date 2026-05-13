#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export VIDEO_PATH="${VIDEO_PATH:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i1_v1/replaced.mp4}"
export OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/trajectorycrafter_smoke_mesh_replace_i1_full30k_v2}"
export PROMPT="${PROMPT:-A daytime urban driving scene at a residential intersection with parked cars, crosswalk markings, and a pedestrian in the foreground.}"

exec bash "$ROOT_DIR/scripts/run_trajectorycrafter_smoke_mesh_replace_i0_v5.sh"
