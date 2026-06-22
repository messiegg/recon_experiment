#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

ensure_config_exists
cd "${WORKSPACE_ROOT}"

RAW_ROOT="${BREIZHCT_PUBLIC_RAW_ROOT:-$(cfg_get breizhct_public_raw_root)}"
REPO="$(resolve_workspace_path "$(cfg_get breizhct_repo)")"
RUN_DIR="${WORKSPACE_ROOT}/runs/public_training"
REPORT="${WORKSPACE_ROOT}/reports/breizhct_public_training_reproduction.md"

python tools/prepare_breizhct_public_training.py \
  --raw-root "${RAW_ROOT}" \
  --official-repo "${REPO}" \
  --run-dir "${RUN_DIR}" \
  --report "${REPORT}"

echo "Prepared BreizhCT public training workspace: ${RUN_DIR}"
echo "Wrote report: ${REPORT}"
