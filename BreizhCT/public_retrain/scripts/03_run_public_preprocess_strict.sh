#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_ROOT="${BREIZHCT_PUBLIC_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/public_training}"
MANIFEST="${OUT_ROOT}/manifests/public_training_cases.csv"
FEATURE_REPORT="${OUT_ROOT}/reports/impact_feature_model_report.json"
PLAN_ROOT="${OUT_ROOT}/KonfAI/Plan_Public_Strict"
DATASET_DIR="${OUT_ROOT}/Dataset/Train/Task_2"

if [[ ! -f "${MANIFEST}" ]]; then
  echo "Missing target manifest: ${MANIFEST}" >&2
  exit 2
fi
if [[ ! -f "${FEATURE_REPORT}" ]]; then
  echo "Missing feature model report: ${FEATURE_REPORT}" >&2
  exit 2
fi
if [[ ! -d "${PLAN_ROOT}" ]]; then
  echo "Missing Plan_Public_Strict: ${PLAN_ROOT}" >&2
  exit 2
fi

python - "${MANIFEST}" "${FEATURE_REPORT}" <<'PY'
import csv
import json
import os
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
feature = json.loads(Path(sys.argv[2]).read_text())
identity = any(row.get("selected_target_type") == "identity_fallback" for row in csv.DictReader(manifest.open()))
if identity and os.environ.get("BREIZHCT_ALLOW_IDENTITY_TRANSFORM") != "1":
    raise SystemExit("Manifest contains identity_fallback, but BREIZHCT_ALLOW_IDENTITY_TRANSFORM=1 is not set.")
if feature.get("used_fallback") and os.environ.get("BREIZHCT_ALLOW_SAM_FALLBACK") != "1":
    raise SystemExit("Feature report uses SAM fallback, but BREIZHCT_ALLOW_SAM_FALLBACK=1 is not set.")
PY

if [[ -e "${DATASET_DIR}" ]]; then
  if [[ "${BREIZHCT_PUBLIC_PREPROCESS_OVERWRITE:-0}" != "1" ]]; then
    echo "Preprocessed Dataset already exists: ${DATASET_DIR}" >&2
    echo "Set BREIZHCT_PUBLIC_PREPROCESS_OVERWRITE=1 to stage it before regenerating." >&2
    exit 2
  fi
  staging="${OUT_ROOT}/_delete_staging/preprocessed_dataset_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$(dirname "${staging}")"
  mv "${DATASET_DIR}" "${staging}"
  echo "Moved previous preprocessed Dataset to ${staging}"
fi

mkdir -p "${OUT_ROOT}/logs" "${OUT_ROOT}/reports"
(
  cd "${OUT_ROOT}"
  PYTHONPATH="${BREIZHCT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python "${BREIZHCT_ROOT}/tools/run_breizhct_public_preprocess.py"
) 2>&1 | tee "${OUT_ROOT}/logs/preprocess_strict.log"

python - "${OUT_ROOT}" <<'PY'
import importlib.util
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
overlay = root / "nnunetv2_totalseg_overlay"
nnunet_spec = importlib.util.find_spec("nnunetv2")
try:
    import totalsegmentator
    version = getattr(totalsegmentator, "__version__", "unknown")
except Exception:
    version = "unavailable"
report = {
    "mode": "public_retrain",
    "preprocessing_output": str(root / "Dataset" / "Train" / "Task_2"),
    "overlay_path": str(overlay) if overlay.exists() else "",
    "nnunetv2_import_path": nnunet_spec.origin if nnunet_spec else "unavailable",
    "totalsegmentator_version": version,
}
(root / "reports" / "preprocessing_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
(root / "reports" / "preprocessing_report.md").write_text(
    "# Public Retrain Preprocessing Report\n\n"
    f"- preprocessing_output: `{report['preprocessing_output']}`\n"
    f"- overlay_path: `{report['overlay_path']}`\n"
    f"- nnunetv2_import_path: `{report['nnunetv2_import_path']}`\n"
    f"- TotalSegmentator version: `{report['totalsegmentator_version']}`\n"
)
PY
