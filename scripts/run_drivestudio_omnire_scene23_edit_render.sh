#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

CKPT="${CKPT:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth}"
CFG="${CFG:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/config.yaml}"
EDIT_JSON="${EDIT_JSON:-$ROOT_DIR/examples/scene23_instance0_lateral_shift.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/custom_render_edit_i0_shift}"
OUT_MP4="${OUT_MP4:-custom_novel_edit_i0_shift.mp4}"
TARGET_FRAMES="${TARGET_FRAMES:-12}"
FPS="${FPS:-24}"

echo "[edit] ROOT_DIR=$ROOT_DIR"
echo "[edit] DRIVESTUDIO_DIR=$DRIVESTUDIO_DIR"
echo "[edit] CKPT=$CKPT"
echo "[edit] CFG=$CFG"
echo "[edit] EDIT_JSON=$EDIT_JSON"
echo "[edit] OUT_DIR=$OUT_DIR"
echo "[edit] TARGET_FRAMES=$TARGET_FRAMES"
echo "[edit] FPS=$FPS"

mkdir -p "$OUT_DIR"
cd "$DRIVESTUDIO_DIR"

PYTHONPATH="$SRC_DIR" \
  "$PYTHON_BIN" -m horizonforge_repro.run.render_omnire_custom_traj \
  --drivestudio_dir "$DRIVESTUDIO_DIR" \
  --ckpt "$CKPT" \
  --cfg "$CFG" \
  --target_frames "$TARGET_FRAMES" \
  --edit_instances_json "$EDIT_JSON" \
  --out_dir "$OUT_DIR" \
  --out_mp4 "$OUT_MP4" \
  --fps "$FPS"
