# Evaluation

Closed-loop evaluation clients for SPAR against any OpenAI-compatible vLLM server (or in-process RTX 5090D engine).

| Recipe | Benchmark | Upstream |
| --- | --- | --- |
| `eval_libero.sh` | LIBERO (Spatial, Object, Goal, 10) | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) |
| `eval_libero_plus.sh` | LIBERO-Plus | [sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) |
| `eval_libero_pro.sh` | LIBERO-Pro (4-perturbation OOD) | [Zxy-MLlab/LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) |
| `eval_robodojo.sh` | RoboDojo (14-DoF dual-arm) | [RoboDojo Paper](https://arxiv.org/abs/2607.04434) |
| `eval_robosuite.sh` | RoboSuite (7-DoF Panda zero-shot; see [ROBOSUITE_GUIDE.md](ROBOSUITE_GUIDE.md)) | [ARISE-Initiative/robosuite](https://github.com/ARISE-Initiative/robosuite) |

## Quick Start

Start a vLLM policy server first (see [Serving](../serving/README.md)), then run an evaluation client:

```bash
# LIBERO (default: Fast zero-CoT mode with BPE-safe JSON prefill)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b \
  SUITES=libero_spatial TASK_IDS=0,1 TRIALS_PER_TASK=1 \
  bash examples/eval/eval_libero.sh

# LIBERO-Plus / LIBERO-Pro (point to the official benchmark checkout)
LIBERO_PLUS_REPO=/path/to/LIBERO-plus MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
  bash examples/eval/eval_libero_plus.sh

LIBERO_PRO_REPO=/path/to/LIBERO-PRO MODEL_ENDPOINT=http://127.0.0.1:8000/v1 \
  bash examples/eval/eval_libero_pro.sh

# RoboDojo (set RUN_MODE=live with ROBODOJO_ROOT under Isaac Sim Python, or RUN_MODE=replay for client smoke tests)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b \
  RUN_MODE=live ROBODOJO_ROOT=/path/to/RoboDojo \
  bash examples/eval/eval_robodojo.sh

# RoboSuite (zero-shot Panda tasks; 1.4.x / 1.5.x compatible, see examples/eval/ROBOSUITE_GUIDE.md)
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b \
  TASKS=Lift,Stack TRIALS_PER_TASK=10 \
  bash examples/eval/eval_robosuite.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_ENDPOINT` | `http://127.0.0.1:8000/v1` | OpenAI-compatible vLLM base URL |
| `SERVED_NAME` | `spar-9b` | Served model name on the endpoint |
| `MODE` | `fast` | `fast` (zero-CoT + BPE-safe prefill) or `think` |
| `SIM_PYTHON` | *(current python)* | Optional isolated Python binary with LIBERO / MuJoCo installed |
| `MESA_DIR` | *(empty)* | Optional Mesa `llvmpipe` prefix for headless CPU rendering |
| `OUT_JSON` | `./eval_outputs/*.json` | Output JSON summary path |
