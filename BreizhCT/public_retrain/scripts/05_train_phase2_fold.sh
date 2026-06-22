#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_ROOT="${BREIZHCT_PUBLIC_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/public_training}"
GPU="${BREIZHCT_PUBLIC_GPU:-0}"
FOLD="${1:-}"
REGION_GROUP="${2:-}"

if [[ -z "${FOLD}" || -z "${REGION_GROUP}" ]]; then
  echo "Usage: $0 FOLD REGION_GROUP" >&2
  exit 2
fi
if [[ "${REGION_GROUP}" != "AB-TH" && "${REGION_GROUP}" != "HN" ]]; then
  echo "REGION_GROUP must be AB-TH or HN." >&2
  exit 2
fi

CONFIG="KonfAI/Plan_Public_Strict/Phase_2/${REGION_GROUP}/Config${FOLD}.yml"
CONFIG_PATH="${OUT_ROOT}/${CONFIG}"
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Missing config: ${CONFIG_PATH}" >&2
  exit 2
fi

explicit_var="BREIZHCT_PHASE1_MODEL_CV${FOLD}"
PHASE1_MODEL="${!explicit_var:-${BREIZHCT_PHASE1_MODEL:-}}"
if [[ -z "${PHASE1_MODEL}" ]]; then
  candidate_dir="${OUT_ROOT}/Checkpoints/Public_Strict/Phase_1/CrossValidation_${FOLD}"
  PHASE1_MODEL="$(find "${candidate_dir}" -maxdepth 1 -type f -name '*.pt' -print 2>/dev/null | sort | tail -n 1 || true)"
fi
if [[ -z "${PHASE1_MODEL}" || ! -f "${PHASE1_MODEL}" ]]; then
  echo "Missing Phase 1 checkpoint for fold ${FOLD}. Set BREIZHCT_PHASE1_MODEL_CV${FOLD}." >&2
  exit 2
fi

COMMAND=(konfai RESUME -y --gpu "${GPU}" --config "${CONFIG}" --model "${PHASE1_MODEL}")
python - "${OUT_ROOT}" "${CONFIG_PATH}" "${FOLD}" "${REGION_GROUP}" "${COMMAND[@]}" <<'PY'
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
config = Path(sys.argv[2])
fold = sys.argv[3]
region_group = sys.argv[4]
command = " ".join(sys.argv[5:])
target_counts = {}
identity = False
manifest = root / "manifests" / "public_training_cases.csv"
if manifest.is_file():
    for row in csv.DictReader(manifest.open()):
        if row.get("included") == "true":
            key = row.get("selected_target_type") or "unknown"
            target_counts[key] = target_counts.get(key, 0) + 1
            identity = identity or key == "identity_fallback"
feature = json.loads((root / "reports" / "impact_feature_model_report.json").read_text()) if (root / "reports" / "impact_feature_model_report.json").is_file() else {}
config_report = json.loads((root / "reports" / "config_diff_report.json").read_text()) if (root / "reports" / "config_diff_report.json").is_file() else {}
payload = {
    "mode": "public_retrain",
    "method_name": "BreizhCT-public-retrain",
    "official_weights_used": False,
    "center_d_missing": True,
    "target_type_counts": target_counts,
    "identity_fallback_used": identity,
    "sam_fallback_used": bool(feature.get("used_fallback")),
    "official_deviation": bool(config_report.get("official_deviation")),
    "phase": "Phase_2",
    "fold": int(fold),
    "region_group": region_group,
    "config_path": str(config),
    "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    "command": command,
    "timestamp": datetime.now(timezone.utc).isoformat(),
}
out = root / "reports" / f"run_provenance_phase2_{region_group}_fold{fold}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2, sort_keys=True))
PY

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
else
  (cd "${OUT_ROOT}" && "${COMMAND[@]}")
fi
