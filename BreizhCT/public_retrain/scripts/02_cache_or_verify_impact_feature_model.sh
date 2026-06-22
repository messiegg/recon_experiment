#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_ROOT="${BREIZHCT_PUBLIC_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/public_training}"
MODEL_CACHE_ROOT="${BREIZHCT_IMPACT_MODEL_CACHE_ROOT:-${OUT_ROOT}/hf_cache}"
REQUESTED_MODEL="${BREIZHCT_REQUESTED_IMPACT_MODEL:-SAM2.1/Small_3_Layers.pt}"
FALLBACK_MODEL="${BREIZHCT_PUBLIC_SAM_FALLBACK_MODEL:-SAM2.1/SAM2.1_Small.pt}"

args=(
  "${BREIZHCT_ROOT}/public_retrain/tools/verify_impact_feature_model.py"
  --model_cache_root "${MODEL_CACHE_ROOT}"
  --requested_model "${REQUESTED_MODEL}"
  --fallback_model "${FALLBACK_MODEL}"
  --report_path "${OUT_ROOT}/reports/impact_feature_model_report.json"
)
if [[ "${BREIZHCT_ALLOW_SAM_FALLBACK:-0}" == "1" ]]; then
  args+=(--allow_sam_fallback)
fi

python "${args[@]}"
