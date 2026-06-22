#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_ROOT="${BREIZHCT_OFFICIAL_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/official_inference}"
KONFAI_OUTPUT_DIR="${BREIZHCT_KONFAI_OUTPUT_DIR:-}"

args=("${BREIZHCT_ROOT}/official_inference/tools/collect_official_predictions.py" --staged_root "${OUT_ROOT}")
if [[ -n "${KONFAI_OUTPUT_DIR}" ]]; then
  args+=(--konfai_output_dir "${KONFAI_OUTPUT_DIR}")
fi

python "${args[@]}"
python "${BREIZHCT_ROOT}/official_inference/tools/write_official_inference_report.py" --staged_root "${OUT_ROOT}"
