#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BREIZHCT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OFFICIAL_ROOT="${BREIZHCT_OFFICIAL_REPO:-${BREIZHCT_ROOT}/third_party/Synthrad2025_Task_2}"
OUT_ROOT="${BREIZHCT_OFFICIAL_OUTPUT_ROOT:-${BREIZHCT_ROOT}/runs/official_inference}"
REPORT="${OUT_ROOT}/reports/official_repo_report.json"

required=(
  "KonfAI/UNetpp.py"
  "KonfAI/UnNormalize.py"
  "Dockerfile"
  "KonfAI/Plan/Phase_1/Config0.yml"
  "KonfAI/Plan/Phase_2/AB-TH/Config0.yml"
  "KonfAI/Plan/Phase_2/HN/Config0.yml"
)

missing=()
for rel in "${required[@]}"; do
  if [[ ! -f "${OFFICIAL_ROOT}/${rel}" ]]; then
    missing+=("${rel}")
  fi
done

if git -C "${OFFICIAL_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  commit="$(git -C "${OFFICIAL_ROOT}" rev-parse HEAD)"
else
  commit="unknown"
fi

mkdir -p "$(dirname "${REPORT}")"
python - "${OFFICIAL_ROOT}" "${REPORT}" "${commit}" "${missing[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
report = Path(sys.argv[2])
commit = sys.argv[3]
missing = sys.argv[4:]
payload = {
    "official_repo": str(root),
    "git_commit": commit,
    "required_files_checked": [
        "KonfAI/UNetpp.py",
        "KonfAI/UnNormalize.py",
        "Dockerfile",
        "KonfAI/Plan/Phase_1/Config0.yml",
        "KonfAI/Plan/Phase_2/AB-TH/Config0.yml",
        "KonfAI/Plan/Phase_2/HN/Config0.yml",
    ],
    "missing_files": missing,
    "ready": not missing,
}
report.write_text(json.dumps(payload, indent=2, sort_keys=True))
print(json.dumps(payload, indent=2, sort_keys=True))
PY

if (( ${#missing[@]} > 0 )); then
  echo "Official repo verification failed: ${missing[*]}" >&2
  exit 2
fi
