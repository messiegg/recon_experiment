#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

ensure_config_exists
cd "${WORKSPACE_ROOT}"

RUN_DIR="${WORKSPACE_ROOT}/runs/public_training"
MODEL_NAME="${BREIZHCT_IMPACT_MODEL_NAME:-SAM2.1/SAM2.1_Small.pt}"
EXPECTED_SIZE="${BREIZHCT_IMPACT_MODEL_SIZE:-135968194}"
MODEL_REPO_SHA="${BREIZHCT_IMPACT_MODEL_REPO_SHA:-0724d9b17f9a7e2a4f46e6b96938d6c0bf47f640}"
MODEL_URL="https://huggingface.co/VBoussot/impact-torchscript-models/resolve/main/${MODEL_NAME}"

MODEL_FILE="${RUN_DIR}/hf_models/impact-torchscript-models/${MODEL_NAME}"
CACHE_REPO="${RUN_DIR}/hf_cache/hub/models--VBoussot--impact-torchscript-models"
CACHE_FILE="${CACHE_REPO}/snapshots/${MODEL_REPO_SHA}/${MODEL_NAME}"

file_size() {
  python - "$1" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
print(path.stat().st_size if path.exists() else 0)
PY
}

stage_existing_if_bad() {
  local path="$1"
  local label="$2"
  if [[ ! -e "${path}" && ! -L "${path}" ]]; then
    return
  fi
  local current_size
  current_size="$(file_size "${path}" 2>/dev/null || printf '0')"
  if [[ "${current_size}" == "${EXPECTED_SIZE}" && ! -L "${path}" ]]; then
    return
  fi
  local staging="${RUN_DIR}/_delete_staging/bad_${label}_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$(dirname "${staging}")"
  mv "${path}" "${staging}"
  echo "Moved bad existing ${label} to ${staging}"
}

mkdir -p "$(dirname "${MODEL_FILE}")" "$(dirname "${CACHE_FILE}")" "${CACHE_REPO}/refs"

if [[ "$(file_size "${MODEL_FILE}")" != "${EXPECTED_SIZE}" ]]; then
  stage_existing_if_bad "${MODEL_FILE}" "impact_model_download"
  echo "Downloading IMPACTSynth model: ${MODEL_URL}"
  curl -L --fail --retry 5 --retry-delay 2 --connect-timeout 30 --max-time 0 -C - -o "${MODEL_FILE}" "${MODEL_URL}"
fi

if [[ "$(file_size "${MODEL_FILE}")" != "${EXPECTED_SIZE}" ]]; then
  echo "Downloaded model has unexpected size: $(file_size "${MODEL_FILE}") bytes, expected ${EXPECTED_SIZE}" >&2
  exit 2
fi

if [[ "$(file_size "${CACHE_FILE}")" != "${EXPECTED_SIZE}" || -L "${CACHE_FILE}" ]]; then
  stage_existing_if_bad "${CACHE_FILE}" "impact_model_cache"
  tmp_file="${CACHE_FILE}.tmp.$$"
  cp "${MODEL_FILE}" "${tmp_file}"
  mv "${tmp_file}" "${CACHE_FILE}"
fi

printf '%s' "${MODEL_REPO_SHA}" > "${CACHE_REPO}/refs/main"
ensure_breizhct_impact_model_cache "${RUN_DIR}"

echo "Cached IMPACTSynth model: ${CACHE_FILE}"
