#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

ensure_config_exists
cd "${WORKSPACE_ROOT}"

RUN_DIR="${WORKSPACE_ROOT}/runs/public_training"
GPU_IDS="$(cfg_get gpu_ids)"
FOLD="${1:-0}"
GROUP="${2:-both}"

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

phase1_model_for_fold() {
  local fold="$1"
  local explicit_var="BREIZHCT_PHASE1_MODEL_CV${fold}"
  local explicit_path="${!explicit_var:-}"
  if [[ -n "${explicit_path}" ]]; then
    printf '%s\n' "${explicit_path}"
    return
  fi
  if [[ -n "${BREIZHCT_PHASE1_MODEL:-}" ]]; then
    printf '%s\n' "${BREIZHCT_PHASE1_MODEL}"
    return
  fi
  find "${RUN_DIR}/Checkpoints/Public/Phase_1/CrossValidation_${fold}" -maxdepth 1 -type f -name "*.pt" -print 2>/dev/null | sort | tail -n 1
}

run_group() {
  local fold="$1"
  local group="$2"
  local model
  model="$(phase1_model_for_fold "${fold}")"
  if [[ -z "${model}" || ! -f "${model}" ]]; then
    echo "Could not find Phase 1 checkpoint for fold ${fold}." >&2
    echo "Run scripts/12_train_breizhct_public_phase1.sh ${fold}, or set BREIZHCT_PHASE1_MODEL_CV${fold}." >&2
    exit 2
  fi
  local config="KonfAI/Plan_Public/Phase_2/${group}/Config${fold}.yml"
  local log="${RUN_DIR}/logs/train_phase2_${group}_cv${fold}.log"
  if [[ ! -f "${RUN_DIR}/${config}" ]]; then
    echo "Missing config: ${RUN_DIR}/${config}" >&2
    exit 2
  fi
  mkdir -p "${RUN_DIR}/logs"
  echo "BreizhCT public Phase 2 ${group} fold ${fold}"
  echo "Config: ${RUN_DIR}/${config}"
  echo "Phase 1 model: ${model}"
  (
    cd "${RUN_DIR}"
    if [[ "${BREIZHCT_PUBLIC_DRY_RUN:-0}" == "1" ]]; then
      printf 'konfai RESUME -y --gpu %q --config %q --model %q --checkpoints-dir Checkpoints --statistics-dir Statistics\n' "${GPU_IDS}" "${config}" "${model}"
    else
      konfai RESUME -y --gpu "${GPU_IDS}" --config "${config}" --model "${model}" --checkpoints-dir Checkpoints --statistics-dir Statistics
    fi
  ) 2>&1 | tee "${log}"
}

ensure_ready
if [[ "${FOLD}" == "all" ]]; then
  folds=(0 1 2 3 4)
else
  folds=("${FOLD}")
fi

for fold in "${folds[@]}"; do
  case "${GROUP}" in
    both)
      run_group "${fold}" "AB-TH"
      run_group "${fold}" "HN"
      ;;
    AB-TH|HN)
      run_group "${fold}" "${GROUP}"
      ;;
    *)
      echo "GROUP must be AB-TH, HN, or both. Got: ${GROUP}" >&2
      exit 2
      ;;
  esac
done
