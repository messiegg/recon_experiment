#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WEIGHTS_ROOT="${BREIZHCT_OFFICIAL_WEIGHTS_ROOT:-}"
OUT_ROOT="${BREIZHCT_OFFICIAL_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/official_inference}"

if [[ -z "${WEIGHTS_ROOT}" ]]; then
  echo "Set BREIZHCT_OFFICIAL_WEIGHTS_ROOT to the Task_2 weights directory." >&2
  exit 2
fi

python "${BREIZHCT_ROOT}/official_inference/tools/verify_official_weights.py" \
  --weights_root "${WEIGHTS_ROOT}" \
  --require_abth "${BREIZHCT_REQUIRE_ABTH:-true}" \
  --require_hn "${BREIZHCT_REQUIRE_HN:-true}" \
  --report_path "${OUT_ROOT}/reports/official_weights_report.json"
