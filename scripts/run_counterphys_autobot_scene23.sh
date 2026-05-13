#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAMPLES_JSON="${SAMPLES_JSON:-$ROOT_DIR/work_dirs/counterphys_interactions_scene23_v1/samples.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/counterphys_autobot_scene23_v1}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"

export PYTHONPATH="$ROOT_DIR/src:$ROOT_DIR/third_party/UniTraj:${PYTHONPATH:-}"

python "$ROOT_DIR/src/horizonforge_repro/run/train_counterphys_autobot.py" \
  --samples_json "$SAMPLES_JSON" \
  --out_dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --device "$DEVICE"
