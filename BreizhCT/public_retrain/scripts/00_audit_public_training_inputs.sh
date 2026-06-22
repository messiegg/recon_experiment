#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_ROOT="${BREIZHCT_PUBLIC_DATA_ROOT:-}"
OUT_ROOT="${BREIZHCT_PUBLIC_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/public_training}"

if [[ -z "${DATA_ROOT}" ]]; then
  echo "Set BREIZHCT_PUBLIC_DATA_ROOT to the public SynthRAD2025 Task 2 root." >&2
  exit 2
fi

python "${BREIZHCT_ROOT}/public_retrain/tools/audit_public_training_inputs.py" \
  --data_root "${DATA_ROOT}" \
  --output_root "${OUT_ROOT}"
