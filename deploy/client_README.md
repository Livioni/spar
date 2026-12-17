# Franka 客户端协议

控制机通过 HTTP 发送 JSON。默认地址为 `http://127.0.0.1:18300`，接口定义见该地址下的 `/openapi.json`。每个任务使用一个会话，按步提交观测。

| 方法 | 路径 | 作用 |
|---|---|---|
| POST | `/v1/sessions` | 提交 `instruction` 和 `cameras`，返回 201 和 `session_id`。 |
| POST | `/v1/sessions/{session_id}/steps` | 提交 `step_id`、`state` 和 `images`，返回 200 和一步预测。 |
| DELETE | `/v1/sessions/{session_id}` | 释放会话及多轮历史，返回 204。 |

## 位姿、夹爪和相机

- `state.O_T_EE` 采用 libfranka 的 `RobotState::O_T_EE`，即末端坐标系 EE 相对于机器人基座 O 的**实测**齐次变换。按列展开为 16 个数，索引 12、13、14 为 x、y、z，单位为米。若驱动返回 4×4 NumPy 矩阵，使用 `matrix.flatten(order="F").tolist()`。服务以该 EE 的原点和轴向作为策略工具坐标系。使用自定义工具时，在采集和执行两侧使用同一标定。
- `state.gripper_width_m` 是两指间的实测总开度，单位为米。使用 Franka Hand 时取 `GripperState::width`。其他平行夹爪可用驱动提供的实测总开度。
- `cameras.agentview` 描述固定场景相机，`cameras.wrist` 可选，描述腕部相机。按实际安装位置和图像方向填写。每步的 `images` 必须包含会话声明的全部相机。值是 JPEG 字节的标准 base64 编码，不带 data URL 前缀。每张最多 8 Mi 个编码字符、1600 万像素。服务保留朝向和宽高比，缩至 512×512 以内，按场景、腕部顺序送入模型。

服务把位置和开度换算成厘米，按 `R = Rz(yaw) · Ry(pitch) · Rx(roll)` 提取弧度角，并沿用 SPAR 的展示精度（0.1 cm、0.01 rad）。基座坐标为 +x 向前、+y 向左、+z 向上。

## 读取预测

- `target.O_T_EE` 是基于本步原始实测位姿算出的**绝对目标**。格式与输入相同，可作为控制机本地轨迹控制器的末端目标。服务按基座坐标累加平移，并将 roll、pitch、yaw 增量分别加到实测角度后重建旋转矩阵。
- `target.gripper` 取 `open`、`close` 或 `hold`。控制机将其映射到本地夹爪的张开、闭合抓取或维持当前状态。
- `delta_action` 是产生上述目标的模型原始增量。`arm.x/y/z` 用厘米，`arm.roll/pitch/yaw` 用弧度。`gripper.width` 的正、负、零分别对应张开、闭合、保持。使用 `target` 时，直接使用该绝对目标即可。
- `session_id` 和 `step_id` 标识本步，`latency_ms` 是服务端一次策略调用的耗时。控制机核对会话和步号，每步只执行一次，等运动结束后重新测量位姿、开度并采集图像。

## 用一张 JPEG 请求一步预测

下面的示例用演示位姿和一张场景 JPEG 联调，仅打印返回值。接入控制机时，把示例的图像、位姿和开度替换为同一时刻附近的传感器读数。若建会话时添加了腕部相机，同时在 `images.wrist` 中发送腕部帧。

```bash
python3 - /path/to/agentview.jpg <<'PY'
import base64
import json
import sys
import urllib.request
from pathlib import Path

base = "http://127.0.0.1:18300"

def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=150) as response:
        if response.status != 204:
            return json.load(response)

jpeg = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode("ascii")
session = call("POST", "/v1/sessions", {
    "instruction": "Pick up the bowl.",
    "cameras": {"agentview": "Fixed camera looking down at the work surface."},
})
path = "/v1/sessions/" + session["session_id"]
try:
    result = call("POST", path + "/steps", {
        "step_id": 0,
        "state": {
            "O_T_EE": [1, 0, 0, 0,  0, -1, 0, 0,  0, 0, -1, 0,  0.449, -0.011, 0.262, 1],
            "gripper_width_m": 0.077,
        },
        "images": {"agentview": jpeg},
    })
    print(json.dumps(result, indent=2))
finally:
    call("DELETE", path)
PY
```

## 步号和重试

从 `step_id=0` 开始逐步递增。等待响应超时或连接中断时，重发刚才的完整请求，沿用原步号、状态和 JPEG 字节。服务会返回最近一步的同一份结果。客户端可用 150 秒读取超时，模型调用超时为 120 秒。更换任务、工具或相机配置时新建会话。

| 状态码 | 处理 |
|---|---|
| `404` | 会话已关闭或 API 已重启，重新建立会话。 |
| `409` | 步号跳跃、过期或同一步已提交了不同的观测，核对本地步号和执行记录。 |
| `422` | 按 `detail` 修正字段、位姿矩阵、开度或图像，重发当前步。 |
| `502` | 后端拒绝输入或模型输出无效。检查服务端日志，必要时新建会话。 |
| `503` | 后端不可用，等 `/readyz` 恢复后重发当前步。 |
