#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FOLDS="${BREIZHCT_PUBLIC_FOLDS:-0 1 2 3 4}"

for fold in ${FOLDS}; do
  bash "${SCRIPT_DIR}/04_train_phase1_fold.sh" "${fold}"
  bash "${SCRIPT_DIR}/05_train_phase2_fold.sh" "${fold}" "AB-TH"
  bash "${SCRIPT_DIR}/05_train_phase2_fold.sh" "${fold}" "HN"
done
