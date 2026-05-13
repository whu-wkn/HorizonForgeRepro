#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SCRIPT="${ROOT_DIR}/scripts/run_trajectorycrafter_smoke_mesh_replace_i0_v5.sh"
LOG_DIR="${ROOT_DIR}/work_dirs/logs"
LOG_FILE="${LOG_DIR}/trajectorycrafter_smoke_mesh_replace_i0_v5.log"
PID_FILE="${LOG_DIR}/trajectorycrafter_smoke_mesh_replace_i0_v5.pid"

mkdir -p "${LOG_DIR}"

if [[ -f "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}")"
  if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "already running: PID ${old_pid}"
    echo "log: ${LOG_FILE}"
    exit 0
  fi
fi

if command -v setsid >/dev/null 2>&1; then
  setsid nohup bash "${RUN_SCRIPT}" >> "${LOG_FILE}" 2>&1 < /dev/null &
else
  nohup bash "${RUN_SCRIPT}" >> "${LOG_FILE}" 2>&1 < /dev/null &
fi

pid=$!
echo "${pid}" > "${PID_FILE}"

echo "started PID ${pid}"
echo "log: ${LOG_FILE}"
echo "pid: ${PID_FILE}"
