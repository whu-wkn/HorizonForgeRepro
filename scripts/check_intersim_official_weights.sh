#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/home/lizhicheng/wkn/HorizonForgeRepro/third_party/InterSim/simulator}"

declare -a REQUIRED=(
  "prediction/M2I/relation_predictor/pretrained/infPred.NoTail.timeOffset.loopx2.IA.v2x.NonStop20.noIntention.0424.model.60.bin"
)

declare -a OPTIONAL=(
  "prediction/M2I/guilded_m_pred/pretrained/LowSpeedGoalDn.model.30.bin"
  "prediction/M2I/marginal_prediction/pretrained/8S.raster.maskNonInfFilterSteadyP5.Loopx10.0410.model.9.bin"
  "prediction/M2I/variety_loss_prediction/pretrained/model.26.bin"
  "prediction/M2I/marginal_prediction_tnt/pretrained/tnt.model.21.bin"
)

echo "InterSim simulator root: ${ROOT}"
echo
echo "Required for default relation predictor:"
missing=0
for rel in "${REQUIRED[@]}"; do
  path="${ROOT}/${rel}"
  if [[ -s "${path}" ]]; then
    size=$(du -h "${path}" | awk '{print $1}')
    echo "OK      ${rel} (${size})"
  else
    echo "MISSING ${rel}"
    missing=1
  fi
done

echo
echo "Optional / other configured M2I predictors:"
for rel in "${OPTIONAL[@]}"; do
  path="${ROOT}/${rel}"
  if [[ -s "${path}" ]]; then
    size=$(du -h "${path}" | awk '{print $1}')
    echo "OK      ${rel} (${size})"
  else
    echo "MISSING ${rel}"
  fi
done

echo
echo "Any model-like files currently under InterSim:"
find "${ROOT}/.." -type f \( -name "*.bin" -o -name "*.pt" -o -name "*.pth" -o -name "*.pickle" \) \
  -printf "%p %s bytes\n" | sort | head -200

exit "${missing}"
