#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/work_dirs/logs"
LOG_FILE="${LOG_DIR}/trajectorycrafter_smoke_mesh_replace_i1_v1.log"
PID_FILE="${LOG_DIR}/trajectorycrafter_smoke_mesh_replace_i1_v1.pid"
OUT_DIR="${ROOT_DIR}/work_dirs/trajectorycrafter_smoke_mesh_replace_i1_full30k_v2"

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    echo "[trajcrafter-bg] running pid=$PID"
  else
    echo "[trajcrafter-bg] not running pid=$PID"
  fi
else
  echo "[trajcrafter-bg] pid file missing"
fi

if [[ -f "$LOG_FILE" ]]; then
  echo "[trajcrafter-bg] log tail:"
  tail -n 40 "$LOG_FILE"
else
  echo "[trajcrafter-bg] log missing"
fi

if [[ -d "$OUT_DIR" ]]; then
  echo "[trajcrafter-bg] outputs:"
  find "$OUT_DIR" -maxdepth 2 -type f | sort
else
  echo "[trajcrafter-bg] output dir missing"
fi
