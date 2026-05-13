#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export VIDEO_PATH="${VIDEO_PATH:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_anchor1_pix2gestalt_texgen60f_rx90_y180_fit_v1/inserted.mp4}"
export OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/trajectorycrafter_smoke_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1}"
export PROMPT="${PROMPT:-A realistic urban driving scene. A small white sedan is inserted into the road ahead and moves consistently with the traffic.}"
export VIDEO_LENGTH="${VIDEO_LENGTH:-12}"
export DIFFUSION_STEPS="${DIFFUSION_STEPS:-8}"
export DEPTH_STEPS="${DEPTH_STEPS:-3}"
export DEVICE="${DEVICE:-cuda:1}"

exec bash "$ROOT_DIR/scripts/run_trajectorycrafter_smoke_mesh_replace_i0_v5.sh"
