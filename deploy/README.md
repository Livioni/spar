# Franka 单臂 SPAR 推理服务

Franka 控制机发送任务、实测末端位姿、夹爪开度和 RGB 图像。H800 上的 `SPAR-9B-RL-LIBERO-Fast` 预测一步相对动作，服务将其换算为 Franka 基座下的绝对末端目标和夹爪指令。轨迹生成与执行由 Franka 控制机负责。

## 在 H800 启动

从项目根目录运行。默认使用本地权重 `checkpoints/SPAR-9B-RL-LIBERO-Fast`。脚本优先使用当前环境中的 vLLM，也可以通过 `SPAR_ENV_BIN` 指定包含 vLLM、FastAPI、Pydantic 2、Uvicorn、NumPy 和 Pillow 的 Python 环境。

```bash
bash deploy/serve_franka.sh
```

API 默认监听 `127.0.0.1:18300`，vLLM 监听 `127.0.0.1:18236`。换版前可在 `/openapi.json` 的 `info.title` 查看当前服务。若旧 API 占用端口，在原启动终端按 Ctrl-C，或用 `FRANKA_PORT` 另选端口。

```bash
curl -fsS http://127.0.0.1:18300/healthz
curl -fsS http://127.0.0.1:18300/readyz
# {"status":"ready","model":"SPAR-9B-RL-LIBERO-Fast"}
```

| 启动参数 | 用途 |
|---|---|
| `BACKEND_MODE=auto` | 默认。后端端口有监听时核对模型名并复用。端口空闲时启动本地 BF16 vLLM。 |
| `BACKEND_MODE=reuse` | 只连接已提供目标模型的 vLLM。 |
| `BACKEND_MODE=start` | 在空闲 GPU 上启动并管理 vLLM。后端端口已被占用时退出。 |
| `FRANKA_PORT`、`VLLM_PORT` | 分别覆盖 API 和 vLLM 端口。 |
| `SPAR_ENV_BIN`、`MODEL_DIR` | 覆盖 Python 环境的 bin 目录和本地权重目录。 |

默认 BF16 配置使用单张 H800、32K 上下文和 0.85 显存利用率。启动后等 `/readyz` 返回 200 再开始推理。Ctrl-C 会结束本次启动的进程。若复用的后端退出，API 的 `/readyz` 会返回 503。API 重启后需要新建会话。

## 从 Franka 控制机连接

若控制机能直接 SSH 到 H800，在控制机运行以下命令，再访问本机的 `18300` 端口。

```bash
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:18300:127.0.0.1:18300 user@h800
```

若使用 Mac 中转，分别在 H800 和 Franka 控制机运行下面对应的命令。将 `user@mac` 换为各自访问 Mac 的 SSH 地址，并保持两个连接运行。

```bash
# H800 上
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -R 127.0.0.1:18301:127.0.0.1:18300 user@mac
```

```bash
# Franka 控制机上
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:18300:127.0.0.1:18301 user@mac
```

控制机上的 `curl -fsS http://127.0.0.1:18300/readyz` 应返回模型名。客户端的字段、单位、重试规则和单步推理示例见 [Franka 客户端协议](client_README.md)。

在 `spar` 环境中运行 `python -m pytest -q tests/test_franka_server.py` 可用模拟 vLLM 验证协议和坐标转换。此 checkpoint 来自 LIBERO 仿真，实机任务效果需要在对应的工具和相机配置下验证。
