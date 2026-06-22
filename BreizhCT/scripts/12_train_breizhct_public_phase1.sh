#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

ensure_config_exists
cd "${WORKSPACE_ROOT}"

RUN_DIR="${WORKSPACE_ROOT}/runs/public_training"
GPU_IDS="$(cfg_get gpu_ids)"
FOLD="${1:-0}"

ensure_ready() {
  if [[ ! -d "${RUN_DIR}/Dataset/Train/Task_2" ]]; then
    echo "Missing preprocessed Dataset: ${RUN_DIR}/Dataset/Train/Task_2" >&2
    echo "Run scripts/11_run_breizhct_public_preprocess.sh first." >&2
    exit 2
  fi
  ensure_breizhct_impact_model_cache "${RUN_DIR}"
  if (( $(ulimit -n) < 65535 )); then
    ulimit -n 65535 || true
  fi
}

run_fold() {
  local fold="$1"
  local config="KonfAI/Plan_Public/Phase_1/Config${fold}.yml"
  local log="${RUN_DIR}/logs/train_phase1_cv${fold}.log"
  if [[ ! -f "${RUN_DIR}/${config}" ]]; then
    echo "Missing config: ${RUN_DIR}/${config}" >&2
    exit 2
  fi
  mkdir -p "${RUN_DIR}/logs"
  echo "BreizhCT public Phase 1 fold ${fold}"
  echo "Config: ${RUN_DIR}/${config}"
  (
    cd "${RUN_DIR}"
    if [[ "${BREIZHCT_PUBLIC_DRY_RUN:-0}" == "1" ]]; then
      printf 'konfai TRAIN -y --gpu %q --config %q --checkpoints-dir Checkpoints --statistics-dir Statistics\n' "${GPU_IDS}" "${config}"
    else
      konfai TRAIN -y --gpu "${GPU_IDS}" --config "${config}" --checkpoints-dir Checkpoints --statistics-dir Statistics
    fi
  ) 2>&1 | tee "${log}"
}

ensure_ready
if [[ "${FOLD}" == "all" ]]; then
  for fold in 0 1 2 3 4; do
    run_fold "${fold}"
  done
else
  run_fold "${FOLD}"
fi
