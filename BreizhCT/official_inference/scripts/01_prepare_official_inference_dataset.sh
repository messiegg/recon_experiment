#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_ROOT="${BREIZHCT_OFFICIAL_DATA_ROOT:-}"
OUT_ROOT="${BREIZHCT_OFFICIAL_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/official_inference}"
REGION="${BREIZHCT_OFFICIAL_REGION:-ALL}"
CASE_MANIFEST="${BREIZHCT_OFFICIAL_CASE_MANIFEST:-}"

if [[ -z "${DATA_ROOT}" ]]; then
  echo "Set BREIZHCT_OFFICIAL_DATA_ROOT to the SynthRAD2025 Task 2 case root." >&2
  exit 2
fi

args=(
  "${BREIZHCT_ROOT}/official_inference/tools/prepare_official_inference_dataset.py"
  --data_root "${DATA_ROOT}"
  --output_root "${OUT_ROOT}"
  --region "${REGION}"
)
if [[ -n "${CASE_MANIFEST}" ]]; then
  args+=(--case_manifest "${CASE_MANIFEST}")
fi
if [[ "${BREIZHCT_OFFICIAL_OVERWRITE:-0}" == "1" ]]; then
  args+=(--overwrite)
fi
if [[ "${BREIZHCT_OFFICIAL_ALLOW_MISSING_MASK:-0}" == "1" ]]; then
  args+=(--allow_missing_mask)
fi

python "${args[@]}"
