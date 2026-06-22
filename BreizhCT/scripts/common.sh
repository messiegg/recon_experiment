#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${WORKSPACE_ROOT}/configs/paths.yaml"
CONFIG_EXAMPLE="${WORKSPACE_ROOT}/configs/paths.example.yaml"
BLOCKERS_PATH="${WORKSPACE_ROOT}/reports/reproduction_blockers.md"

ensure_workspace_dirs() {
  mkdir -p \
    "${WORKSPACE_ROOT}/configs" \
    "${WORKSPACE_ROOT}/manifests" \
    "${WORKSPACE_ROOT}/tools" \
    "${WORKSPACE_ROOT}/scripts" \
    "${WORKSPACE_ROOT}/third_party" \
    "${WORKSPACE_ROOT}/runs/public_training" \
    "${WORKSPACE_ROOT}/reports"
}

ensure_config_exists() {
  ensure_workspace_dirs
  if [[ ! -f "${CONFIG_PATH}" ]]; then
    cp "${CONFIG_EXAMPLE}" "${CONFIG_PATH}"
    echo "Created ${CONFIG_PATH} from paths.example.yaml."
    echo "Fill configs/paths.yaml before running data preparation, inference, or training."
    exit 2
  fi
}

cfg_get() {
  local key="$1"
  python - "$CONFIG_PATH" "$key" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
key = sys.argv[2]
pattern = re.compile(rf"^\s*{re.escape(key)}\s*:\s*(.*?)\s*$")
for line in path.read_text().splitlines():
    match = pattern.match(line)
    if not match:
        continue
    value = match.group(1).strip()
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        value = value[1:-1]
    print(value)
    sys.exit(0)
sys.exit(1)
PY
}

cfg_bool() {
  local key="$1"
  local value
  value="$(cfg_get "$key" | tr '[:upper:]' '[:lower:]')"
  [[ "$value" == "true" || "$value" == "1" || "$value" == "yes" ]]
}

is_placeholder() {
  local value="$1"
  [[ -z "$value" || "$value" == /path/to/* ]]
}

require_config_path() {
  local key="$1"
  local value
  value="$(cfg_get "$key")"
  if is_placeholder "$value"; then
    echo "Config key '${key}' is still a placeholder: ${value}" >&2
    echo "Edit ${CONFIG_PATH} and rerun." >&2
    exit 2
  fi
  printf '%s\n' "$value"
}

resolve_workspace_path() {
  local value="$1"
  if [[ "$value" = /* ]]; then
    printf '%s\n' "$value"
  else
    printf '%s\n' "${WORKSPACE_ROOT}/${value}"
  fi
}

append_blocker() {
  local method="$1"
  local blocker="$2"
  local evidence="$3"
  local action="$4"
  local completed="$5"
  mkdir -p "$(dirname "$BLOCKERS_PATH")"
  if [[ ! -f "$BLOCKERS_PATH" ]]; then
    {
      echo "# Reproduction Blockers"
      echo
      echo "| method | blocker | evidence from local repo files | required user action | what was still completed |"
      echo "|---|---|---|---|---|"
    } > "$BLOCKERS_PATH"
  fi
  printf '| %s | %s | %s | %s | %s |\n' "$method" "$blocker" "$evidence" "$action" "$completed" >> "$BLOCKERS_PATH"
}

require_command() {
  local command_name="$1"
  local method="$2"
  local action="$3"
  if ! command -v "$command_name" >/dev/null 2>&1; then
    append_blocker "$method" "Missing command: ${command_name}" "command -v ${command_name} failed" "$action" "Wrapper reached dependency check."
    echo "Missing command: ${command_name}" >&2
    exit 127
  fi
}

ensure_breizhct_impact_model_cache() {
  local run_dir="$1"
  export BREIZHCT_IMPACT_MODEL_NAME="${BREIZHCT_IMPACT_MODEL_NAME:-SAM2.1/SAM2.1_Small.pt}"
  export HF_HOME="${BREIZHCT_HF_HOME:-${run_dir}/hf_cache}"

  local local_files_only="1"
  if [[ "${BREIZHCT_IMPACT_ALLOW_DOWNLOAD:-0}" == "1" ]]; then
    unset HF_HUB_OFFLINE
    local_files_only="0"
  else
    export HF_HUB_OFFLINE=1
  fi

  python - "${BREIZHCT_IMPACT_MODEL_NAME}" "${local_files_only}" <<'PY'
import sys
from huggingface_hub import hf_hub_download

model_name = sys.argv[1]
local_files_only = sys.argv[2] == "1"
try:
    path = hf_hub_download(
        repo_id="VBoussot/impact-torchscript-models",
        filename=model_name,
        repo_type="model",
        local_files_only=local_files_only,
    )
except Exception as exc:
    mode = "local Hugging Face cache" if local_files_only else "Hugging Face download/cache"
    raise SystemExit(
        f"Missing IMPACTSynth model {model_name!r} in {mode}. "
        "Run scripts/10b_cache_breizhct_impact_model.sh after preparing the workspace, "
        "or set BREIZHCT_IMPACT_ALLOW_DOWNLOAD=1 if this server can reach Hugging Face. "
        f"Original error: {type(exc).__name__}: {exc}"
    )
print(f"IMPACTSynth model cache ok: {path}")
PY
}
