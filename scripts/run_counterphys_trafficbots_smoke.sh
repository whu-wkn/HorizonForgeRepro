#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/lizhicheng/wkn/HorizonForgeRepro"
TB_DIR="${ROOT_DIR}/third_party/TrafficBotsV1.5"
VENV_PYTHON="${ROOT_DIR}/.venv_trafficbots_base/bin/python"
ENV_NAME="${TRAFFIC_BOTS_ENV:-traffic_bots}"
GPU_COUNT="${TRAFFIC_BOTS_GPUS:-1}"
LIMIT_TRAIN_BATCHES="${TRAFFIC_BOTS_LIMIT_TRAIN_BATCHES:-10}"
OUT_DIR="${TRAFFIC_BOTS_OUT_DIR:-${ROOT_DIR}/work_dirs/trafficbots_counterphys_smoke}"

cd "${TB_DIR}"

COMMON_ARGS=(
  datamodule=counterphys_json
  model=sim_agent
  callbacks=empty
  loggers=empty
  action=fit
  "trainer.gpus=${GPU_COUNT}"
  trainer.precision=32
  "trainer.limit_train_batches=${LIMIT_TRAIN_BATCHES}"
  trainer.limit_val_batches=0
  trainer.num_sanity_val_steps=0
  trainer.max_epochs=1
  trainer.log_every_n_steps=1
  model.time_step_current=19
  model.time_step_gt=49
  model.time_step_end=49
  model.n_joint_future_womd=1
  model.n_joint_future_wosac=1
  model.pre_processing.scene_centric.navi_mode=dummy
  model.pre_processing.scene_centric.dropout_p_history=0.0
  model.model.latent_encoder.temporal_down_sample_rate=1
  "hydra.run.dir=${OUT_DIR}"
)

if [[ -x "${VENV_PYTHON}" ]]; then
  "${VENV_PYTHON}" -u src/run.py "${COMMON_ARGS[@]}"
else
  conda run -n "${ENV_NAME}" python -u src/run.py "${COMMON_ARGS[@]}"
fi
