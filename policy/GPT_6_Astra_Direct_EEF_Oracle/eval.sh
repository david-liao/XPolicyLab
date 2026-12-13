#!/usr/bin/env bash
# GPT_6_Astra_Direct_EEF given the simulator's object poses with every
# observation: a diagnostic upper bound on what perfect localisation buys, not a
# deployable policy. See GPT_6_Astra_Direct_EEF/perception.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export XPL_POLICY_NAME="$(basename "${SCRIPT_DIR}")"
export XPL_DEPLOY_YML="${SCRIPT_DIR}/deploy.yml"
export XPL_CONDITION=L4-inspect-eef-oracle
export L4_INSPECT_TRACE_NAMESPACE=xpolicylab-l4-inspect-eef-oracle
export L4_INSPECT_PERCEPTION=oracle

exec bash "${SCRIPT_DIR}/../GPT_6_Astra_Direct_EEF/eval.sh" "$@"
