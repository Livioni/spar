#!/usr/bin/env bash
# Run the Franka API and optionally its H800 BF16 vLLM backend.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# The H800 notebook's system vLLM predates Qwen3.5 support.
active_env="${VIRTUAL_ENV:-${CONDA_PREFIX:-}}"
if [[ -n "${SPAR_ENV_BIN:-}" ]]; then
    export PATH="$SPAR_ENV_BIN:$PATH"
elif [[ -n "$active_env" && -x "$active_env/bin/vllm" ]]; then
    export PATH="$active_env/bin:$PATH"
elif [[ -x /home/tione/notebook/Miniconda/envs/spar/bin/vllm ]]; then
    export PATH="/home/tione/notebook/Miniconda/envs/spar/bin:$PATH"
fi

export VLLM_PORT="${VLLM_PORT:-18236}"
FRANKA_PORT="${FRANKA_PORT:-18300}"
BACKEND_MODE="${BACKEND_MODE:-auto}"
export SPAR_MODEL_NAME="${SPAR_MODEL_NAME:-SPAR-9B-RL-LIBERO-Fast}"
checkpoint="${MODEL_DIR:-$PWD/checkpoints/$SPAR_MODEL_NAME}"

case "$BACKEND_MODE" in
    auto|reuse|start) ;;
    *) echo "BACKEND_MODE must be auto, reuse, or start" >&2; exit 2 ;;
esac
if [[ "$FRANKA_PORT" == "$VLLM_PORT" ]]; then
    echo "FRANKA_PORT and VLLM_PORT must differ" >&2
    exit 2
fi

port_in_use() {
    python - "$1" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.settimeout(2)
    sys.exit(0 if sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
PY
}

api=(python -m uvicorn deploy.franka_server:create_app --factory --host 127.0.0.1 --port "$FRANKA_PORT" --workers 1)
if port_in_use "$FRANKA_PORT"; then
    echo "API port $FRANKA_PORT is occupied. Check http://127.0.0.1:$FRANKA_PORT/openapi.json" >&2
    exit 1
fi
if port_in_use "$VLLM_PORT"; then
    if [[ "$BACKEND_MODE" == start ]]; then
        echo "Backend port $VLLM_PORT is occupied. Use BACKEND_MODE=reuse for an existing model." >&2
        exit 1
    fi
    python -c 'from deploy.franka_server import check_model; check_model()'
    echo "Reusing $SPAR_MODEL_NAME on port $VLLM_PORT. The backend is owned by its original launcher."
    exec "${api[@]}"
fi
if [[ "$BACKEND_MODE" == reuse ]]; then
    echo "No backend on port $VLLM_PORT. When the GPU is free, rerun with BACKEND_MODE=start." >&2
    exit 1
fi
[[ -r "$checkpoint/model.safetensors" ]] || { echo "Missing weights in $checkpoint" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}" MAX_JOBS="${MAX_JOBS:-4}"

backend_pid=""
api_pid=""
cleanup() {
    trap - EXIT INT TERM
    for pid in "$api_pid" "$backend_pid"; do
        if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

vllm serve "$checkpoint" --served-model-name "$SPAR_MODEL_NAME" --host 127.0.0.1 --port "$VLLM_PORT" \
    --dtype bfloat16 --max-model-len 32768 --max-num-seqs 24 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.85 --enable-prefix-caching --mamba-cache-mode align \
    --mm-processor-cache-gb 8 --limit-mm-per-prompt '{"image":{"count":70,"width":512,"height":512},"video":0}' \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,12,16,20,24]}' \
    --kernel-config '{"enable_flashinfer_autotune":false}' --disable-uvicorn-access-log &
backend_pid=$!
"${api[@]}" &
api_pid=$!
wait -n "$api_pid" "$backend_pid"
