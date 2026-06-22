#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OFFICIAL_REPO="${BREIZHCT_OFFICIAL_REPO:-${BREIZHCT_ROOT}/third_party/Synthrad2025_Task_2}"
WEIGHTS_ROOT="${BREIZHCT_OFFICIAL_WEIGHTS_ROOT:-}"
OUT_ROOT="${BREIZHCT_OFFICIAL_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/official_inference}"
GPU="${BREIZHCT_OFFICIAL_GPU:-0}"
DRY_RUN="${DRY_RUN:-0}"

if [[ -z "${WEIGHTS_ROOT}" ]]; then
  echo "Set BREIZHCT_OFFICIAL_WEIGHTS_ROOT to the Task_2 weights directory." >&2
  exit 2
fi

python "${BREIZHCT_ROOT}/official_inference/tools/generate_official_prediction_commands.py" \
  --official_repo "${OFFICIAL_REPO}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --staged_root "${OUT_ROOT}" \
  --region_group "AB-TH" \
  --gpu "${GPU}" \
  --dry_run "$([[ "${DRY_RUN}" == "1" ]] && printf true || printf false)"
