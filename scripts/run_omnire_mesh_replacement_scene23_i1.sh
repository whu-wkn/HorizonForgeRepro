#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export REPLACE_INSTANCE_ID="${REPLACE_INSTANCE_ID:-1}"
export OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i1_v1}"

exec bash "$ROOT_DIR/scripts/run_omnire_mesh_replacement_scene23_i0.sh"
