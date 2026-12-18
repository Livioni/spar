#!/usr/bin/env bash
# Start the Franka API with this checkout's CoSFT weights.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export SPAR_MODEL_NAME=SPAR-9B-CoSFT
export MODEL_DIR="$PWD/checkpoints/$SPAR_MODEL_NAME"
exec bash deploy/serve_franka.sh
