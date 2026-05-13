#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/lizhicheng/wkn/HorizonForgeRepro"
TB_DIR="${ROOT_DIR}/third_party/TrafficBotsV1.5"

WOMD_DIR="${WOMD_DIR:-/home/lizhicheng/wkn/waymo_motion_v_1_2_0/uncompressed/scenario}"
OUT_DIR="${OUT_DIR:-/home/lizhicheng/wkn/waymo_motion_v_1_2_0/h5_wosac}"
PYTHON_BIN="${TRAFFIC_BOTS_PACK_PYTHON:-python}"

mkdir -p "${OUT_DIR}"

run_pack () {
  local split="$1"
  shift
  "${PYTHON_BIN}" -u "${TB_DIR}/scripts/pack_h5_womd.py" \
    --dataset="${split}" \
    --data-dir="${WOMD_DIR}" \
    --out-dir="${OUT_DIR}" \
    "$@"
}

run_pickle_val () {
  "${PYTHON_BIN}" -u "${TB_DIR}/scripts/pickle_val_scenario.py" \
    --tfrecord-dir="${WOMD_DIR}/validation" \
    --out-dir="${OUT_DIR}/val_scenarios"
}

case "${1:-all}" in
  training)
    run_pack training
    ;;
  validation)
    run_pack validation --rand-pos=-1 --rand-yaw=-1
    run_pickle_val
    ;;
  testing)
    run_pack testing --rand-pos=-1 --rand-yaw=-1
    ;;
  all)
    run_pack training
    run_pack validation --rand-pos=-1 --rand-yaw=-1
    run_pickle_val
    run_pack testing --rand-pos=-1 --rand-yaw=-1
    ;;
  *)
    echo "Usage: $0 [training|validation|testing|all]" >&2
    exit 1
    ;;
esac
