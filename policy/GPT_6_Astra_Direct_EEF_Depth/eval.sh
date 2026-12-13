#!/usr/bin/env bash
# GPT_6_Astra_Direct_EEF plus pixel_to_world / world_to_pixel queries backed by
# rendered metric depth. See GPT_6_Astra_Direct_EEF/perception.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
env_cfg_type=${4:-}
if [[ "${env_cfg_type}" != "arx_x5_depth" ]]; then
    echo "[L4][ERROR] $(basename "${SCRIPT_DIR}") reads rendered depth; run it with env_cfg arx_x5_depth, got '${env_cfg_type}'." >&2
    exit 2
fi
export XPL_POLICY_NAME="$(basename "${SCRIPT_DIR}")"
export XPL_DEPLOY_YML="${SCRIPT_DIR}/deploy.yml"
export XPL_CONDITION=L4-inspect-eef-depth
export L4_INSPECT_TRACE_NAMESPACE=xpolicylab-l4-inspect-eef-depth
export L4_INSPECT_PERCEPTION=depth

exec bash "${SCRIPT_DIR}/../GPT_6_Astra_Direct_EEF/eval.sh" "$@"
