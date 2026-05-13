#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SCRIPT="${ROOT_DIR}/scripts/run_trajectorycrafter_smoke_mesh_replace_i1_v1.sh"
LOG_DIR="${ROOT_DIR}/work_dirs/logs"
LOG_FILE="${LOG_DIR}/trajectorycrafter_smoke_mesh_replace_i1_v1.log"
PID_FILE="${LOG_DIR}/trajectorycrafter_smoke_mesh_replace_i1_v1.pid"

mkdir -p "$LOG_DIR"

nohup bash "$RUN_SCRIPT" >"$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" >"$PID_FILE"

echo "[trajcrafter-bg] started pid=$PID"
echo "[trajcrafter-bg] log=$LOG_FILE"
echo "[trajcrafter-bg] pid_file=$PID_FILE"
