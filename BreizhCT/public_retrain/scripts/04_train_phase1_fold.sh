#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_ROOT="${BREIZHCT_PUBLIC_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/public_training}"
GPU="${BREIZHCT_PUBLIC_GPU:-0}"
FOLD="${1:-}"

if [[ -z "${FOLD}" ]]; then
  echo "Usage: $0 FOLD" >&2
  exit 2
fi

CONFIG="KonfAI/Plan_Public_Strict/Phase_1/Config${FOLD}.yml"
CONFIG_PATH="${OUT_ROOT}/${CONFIG}"
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Missing config: ${CONFIG_PATH}" >&2
  exit 2
fi

COMMAND=(konfai TRAIN -y --gpu "${GPU}" --config "${CONFIG}")
python - "${OUT_ROOT}" "${CONFIG_PATH}" "${FOLD}" "${GPU}" "${COMMAND[@]}" <<'PY'
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
config = Path(sys.argv[2])
fold = sys.argv[3]
command = " ".join(sys.argv[5:])
manifest = root / "manifests" / "public_training_cases.csv"
target_counts = {}
identity = False
if manifest.is_file():
    for row in csv.DictReader(manifest.open()):
        if row.get("included") == "true":
            key = row.get("selected_target_type") or "unknown"
            target_counts[key] = target_counts.get(key, 0) + 1
            identity = identity or key == "identity_fallback"
feature = json.loads((root / "reports" / "impact_feature_model_report.json").read_text()) if (root / "reports" / "impact_feature_model_report.json").is_file() else {}
config_report = json.loads((root / "reports" / "config_diff_report.json").read_text()) if (root / "reports" / "config_diff_report.json").is_file() else {}
digest = hashlib.sha256(config.read_bytes()).hexdigest()
payload = {
    "mode": "public_retrain",
    "method_name": "BreizhCT-public-retrain",
    "official_weights_used": False,
    "center_d_missing": True,
    "target_type_counts": target_counts,
    "identity_fallback_used": identity,
    "sam_fallback_used": bool(feature.get("used_fallback")),
    "official_deviation": bool(config_report.get("official_deviation")),
    "phase": "Phase_1",
    "fold": int(fold),
    "region_group": "ALL",
    "config_path": str(config),
    "config_sha256": digest,
    "command": command,
    "timestamp": datetime.now(timezone.utc).isoformat(),
}
out = root / "reports" / f"run_provenance_phase1_fold{fold}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2, sort_keys=True))
PY

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
else
  (cd "${OUT_ROOT}" && "${COMMAND[@]}")
fi
