#!/usr/bin/env bash
# Thin wrapper forwarding to examples/eval/eval_robosuite.sh.
# Usage:
#   MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b bash scripts/eval_robosuite.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

exec bash "${REPO_ROOT}/examples/eval/eval_robosuite.sh" "$@"
