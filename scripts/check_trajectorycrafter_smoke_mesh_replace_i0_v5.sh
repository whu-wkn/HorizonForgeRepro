#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${ROOT_DIR}/work_dirs/logs"
LOG_FILE="${LOG_DIR}/trajectorycrafter_smoke_mesh_replace_i0_v5.log"
PID_FILE="${LOG_DIR}/trajectorycrafter_smoke_mesh_replace_i0_v5.pid"
OUT_DIR="${ROOT_DIR}/work_dirs/trajectorycrafter_smoke_mesh_replace_i0_full30k_v2"
HF_HOME="${ROOT_DIR}/third_party/trajectorycrafter/.hf_cache"
GEN_VIDEO="$(find "${OUT_DIR}" -maxdepth 3 -type f -name 'gen.mp4' | head -n 1)"
LATEST_XET_LOG="$(find "${HF_HOME}/xet/logs" -maxdepth 1 -type f -name 'xet_*.log' | sort | tail -n 1)"
LATEST_INCOMPLETE="$(find "${HF_HOME}" -maxdepth 5 -type f -name '*.incomplete' | sort | tail -n 1)"

if [[ -f "${PID_FILE}" ]]; then
  pid="$(cat "${PID_FILE}")"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    echo "status: running (PID ${pid})"
  else
    echo "status: not running"
  fi
else
  echo "status: no pid file"
fi

echo "out_dir: ${OUT_DIR}"
find "${OUT_DIR}" -maxdepth 3 -type f | wc -l | awk '{print "output_files: " $1}'
du -sh "${OUT_DIR}" | awk '{print "output_size: " $1}'

echo "hf_home: ${HF_HOME}"
du -sh "${HF_HOME}" | awk '{print "cache_size: " $1}'
find "${HF_HOME}" -maxdepth 5 -name '*.incomplete' | wc -l | awk '{print "incomplete_blobs: " $1}'
if [[ -n "${LATEST_INCOMPLETE}" ]]; then
  echo "latest_incomplete: ${LATEST_INCOMPLETE}"
  stat -c 'incomplete_size_bytes=%s incomplete_mtime=%y' "${LATEST_INCOMPLETE}"
fi

if [[ -n "${GEN_VIDEO}" ]]; then
  echo "gen_video: ${GEN_VIDEO}"
  ffprobe -v error -show_entries format=duration,size -of default=noprint_wrappers=1:nokey=0 "${GEN_VIDEO}"
else
  echo "gen_video: missing"
fi

if [[ -f "${LOG_FILE}" ]]; then
  echo "log: ${LOG_FILE}"
  tr '\r' '\n' < "${LOG_FILE}" | grep -v '^[[:space:]]*$' | tail -n 20
else
  echo "log: missing"
fi

if [[ -n "${LATEST_XET_LOG}" ]]; then
  echo "xet_log: ${LATEST_XET_LOG}"
  tail -n 10 "${LATEST_XET_LOG}"
fi
