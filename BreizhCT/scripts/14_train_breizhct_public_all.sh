#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FOLDS="${BREIZHCT_PUBLIC_FOLDS:-0 1 2 3 4}"

for fold in ${FOLDS}; do
  bash "${SCRIPT_DIR}/12_train_breizhct_public_phase1.sh" "${fold}"
  bash "${SCRIPT_DIR}/13_train_breizhct_public_phase2.sh" "${fold}" both
done
