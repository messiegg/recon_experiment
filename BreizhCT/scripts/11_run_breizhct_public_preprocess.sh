#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

ensure_config_exists
cd "${WORKSPACE_ROOT}"

RUN_DIR="${WORKSPACE_ROOT}/runs/public_training"
DATASET_DIR="${RUN_DIR}/Dataset/Train/Task_2"

if [[ ! -d "${RUN_DIR}/raw_data/Train/Task_2" ]]; then
  echo "Missing raw staging directory: ${RUN_DIR}/raw_data/Train/Task_2" >&2
  echo "Run scripts/10_prepare_breizhct_public_training.sh first." >&2
  exit 2
fi

if [[ -e "${DATASET_DIR}" ]]; then
  if [[ "${BREIZHCT_PUBLIC_PREPROCESS_OVERWRITE:-0}" != "1" ]]; then
    echo "Preprocessed Dataset already exists: ${DATASET_DIR}" >&2
    echo "Set BREIZHCT_PUBLIC_PREPROCESS_OVERWRITE=1 to move it to _delete_staging and regenerate." >&2
    exit 2
  fi
  STAGING="${RUN_DIR}/_delete_staging/preprocessed_dataset_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$(dirname "${STAGING}")"
  mv "${DATASET_DIR}" "${STAGING}"
  echo "Moved previous preprocessed Dataset to ${STAGING}"
fi

mkdir -p "${RUN_DIR}/tmp" "${RUN_DIR}/logs"

(
  cd "${RUN_DIR}"
  PYTHONPATH="${WORKSPACE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python "${WORKSPACE_ROOT}/tools/run_breizhct_public_preprocess.py"
) 2>&1 | tee "${RUN_DIR}/logs/preprocess.log"

echo "Preprocessed BreizhCT public training data under ${DATASET_DIR}"
