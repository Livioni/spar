#!/usr/bin/env bash
# Launch closed-loop RoboSuite (1.4.x / 1.5.x) evaluation against an OpenAI-compatible vLLM server (or inproc).
# Usage:
#   MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b TASKS=Lift,Stack bash examples/eval/eval_robosuite.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_ENDPOINT="${MODEL_ENDPOINT:-http://127.0.0.1:8000/v1}"
SERVED_NAME="${SERVED_NAME:-spar-9b}"
MODE="${MODE:-fast}"                                         # fast | think
TASKS="${TASKS:-Lift,Stack}"
TRIALS_PER_TASK="${TRIALS_PER_TASK:-10}"
SEED_BASE="${SEED_BASE:-100}"
MAX_TURNS="${MAX_TURNS:-30}"
MAX_SIM_STEPS="${MAX_SIM_STEPS:-400}"
CAMERA_SIZE="${CAMERA_SIZE:-512}"
TEMPERATURE="${TEMPERATURE:-0.2}"
SIM_PYTHON="${SIM_PYTHON:-}"
MESA_DIR="${MESA_DIR:-}"
OUT_JSON="${OUT_JSON:-./eval_outputs/robosuite.json}"

EXTRA_ARGS=()
[ -n "${SIM_PYTHON}" ] && EXTRA_ARGS+=(--sim-python "${SIM_PYTHON}")
[ -n "${MESA_DIR}" ] && EXTRA_ARGS+=(--mesa-dir "${MESA_DIR}")

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON_BIN}" "${SCRIPT_DIR}/eval_robosuite.py" \
  --backend http \
  --base-url "${MODEL_ENDPOINT}" \
  --served-name "${SERVED_NAME}" \
  --mode "${MODE}" \
  --tasks "${TASKS}" \
  --trials-per-task "${TRIALS_PER_TASK}" \
  --seed-base "${SEED_BASE}" \
  --max-turns "${MAX_TURNS}" \
  --max-sim-steps "${MAX_SIM_STEPS}" \
  --camera-size "${CAMERA_SIZE}" \
  --temperature "${TEMPERATURE}" \
  --out "${OUT_JSON}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
