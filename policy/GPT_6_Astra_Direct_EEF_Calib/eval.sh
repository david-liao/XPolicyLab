#!/usr/bin/env bash
# GPT_6_Astra_Direct_EEF plus calibrated-camera pixel_to_world / world_to_pixel
# queries (ray-plane, no depth). See GPT_6_Astra_Direct_EEF/perception.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export XPL_POLICY_NAME="$(basename "${SCRIPT_DIR}")"
export XPL_DEPLOY_YML="${SCRIPT_DIR}/deploy.yml"
export XPL_CONDITION=L4-inspect-eef-calib
export L4_INSPECT_TRACE_NAMESPACE=xpolicylab-l4-inspect-eef-calib
export L4_INSPECT_PERCEPTION=calib

exec bash "${SCRIPT_DIR}/../GPT_6_Astra_Direct_EEF/eval.sh" "$@"
