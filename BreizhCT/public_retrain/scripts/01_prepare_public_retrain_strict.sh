#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_ROOT="${BREIZHCT_PUBLIC_DATA_ROOT:-}"
OUT_ROOT="${BREIZHCT_PUBLIC_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/public_training}"
OFFICIAL_REPO="${BREIZHCT_OFFICIAL_REPO:-${BREIZHCT_ROOT}/third_party/Synthrad2025_Task_2}"
MODEL_CACHE_ROOT="${BREIZHCT_IMPACT_MODEL_CACHE_ROOT:-${OUT_ROOT}/hf_cache}"
REQUESTED_MODEL="${BREIZHCT_REQUESTED_IMPACT_MODEL:-SAM2.1/Small_3_Layers.pt}"
FALLBACK_MODEL="${BREIZHCT_PUBLIC_SAM_FALLBACK_MODEL:-SAM2.1/SAM2.1_Small.pt}"
REGION="${BREIZHCT_PUBLIC_REGION:-ALL}"
PREFERRED_TARGET="${BREIZHCT_PREFERRED_TARGET:-impact}"

if [[ -z "${DATA_ROOT}" ]]; then
  echo "Set BREIZHCT_PUBLIC_DATA_ROOT to the public SynthRAD2025 Task 2 root." >&2
  exit 2
fi

identity_args=()
if [[ "${BREIZHCT_ALLOW_IDENTITY_TRANSFORM:-0}" == "1" ]]; then
  identity_args+=(--allow_identity_transform)
fi

resolve_args=(
  "${BREIZHCT_ROOT}/public_retrain/tools/resolve_training_targets.py"
  --data_root "${DATA_ROOT}"
  --output_root "${OUT_ROOT}"
  --preferred_target "${PREFERRED_TARGET}"
  --region "${REGION}"
)
if [[ -n "${BREIZHCT_IMPACT_REGISTRATION_ROOT:-}" ]]; then
  resolve_args+=(--impact_registration_root "${BREIZHCT_IMPACT_REGISTRATION_ROOT}")
fi
if [[ -n "${BREIZHCT_ELASTIX_REGISTRATION_ROOT:-}" ]]; then
  resolve_args+=(--elastix_registration_root "${BREIZHCT_ELASTIX_REGISTRATION_ROOT}")
fi
resolve_args+=("${identity_args[@]}")

python "${resolve_args[@]}"

sam_args=()
if [[ "${BREIZHCT_ALLOW_SAM_FALLBACK:-0}" == "1" ]]; then
  sam_args+=(--allow_sam_fallback)
fi

python "${BREIZHCT_ROOT}/public_retrain/tools/verify_impact_feature_model.py" \
  --model_cache_root "${MODEL_CACHE_ROOT}" \
  --requested_model "${REQUESTED_MODEL}" \
  --fallback_model "${FALLBACK_MODEL}" \
  --report_path "${OUT_ROOT}/reports/impact_feature_model_report.json" \
  "${sam_args[@]}"

resolved_model="$(python - "${OUT_ROOT}/reports/impact_feature_model_report.json" <<'PY'
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text())["resolved_model"])
PY
)"

rewrite_args=(
  "${BREIZHCT_ROOT}/public_retrain/tools/rewrite_konfai_configs_strict.py"
  --official_plan_root "${OFFICIAL_REPO}/KonfAI/Plan"
  --output_root "${OUT_ROOT}"
  --resolved_model "${resolved_model}"
)
if [[ -n "${BREIZHCT_NON_OFFICIAL_OVERRIDE_BATCH_SIZE:-}" ]]; then
  rewrite_args+=(--non_official_override_batch_size "${BREIZHCT_NON_OFFICIAL_OVERRIDE_BATCH_SIZE}")
fi
if [[ -n "${BREIZHCT_NON_OFFICIAL_OVERRIDE_PATCH_SIZE:-}" ]]; then
  rewrite_args+=(--non_official_override_patch_size "${BREIZHCT_NON_OFFICIAL_OVERRIDE_PATCH_SIZE}")
fi

python "${rewrite_args[@]}"
python "${BREIZHCT_ROOT}/public_retrain/tools/write_public_retrain_report.py" --output_root "${OUT_ROOT}"
