"""Zero-dependency OpenAI-compatible vLLM action client & edge inference helpers for SPAR.

Importable from any simulator Python environment (LIBERO, RoboDojo, RoboCasa, RoboTwin 2.0)
with only Python stdlib + Pillow (and optional numpy), matching SPAR's canonical CUA-style
multi-turn JSON protocol, BPE-safe header prefill, UUID multimodal image caching, and
Anchored Periodic Vision Compaction (M=8, W=6).
"""
from __future__ import annotations

import base64
import io
import json
import re
import sys
import time
import urllib.request
from typing import Any, Sequence

from PIL import Image

from spar.inference.suffix_spec import (
    AnchoredCompactionConfig,
    select_retained_visual_turns,
    should_compact_history,
)

CANONICAL_SYSTEM_PROMPT_TEMPLATE = """\
You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

{environment}## TASK

{instruction}"""

DEFAULT_TURN_REMINDER = (
    "The current camera frames follow. End your response with one json block containing the next action."
)
JSON_BLOCK_PATTERN = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def format_robot_system_prompt(
    environment_prompt: str,
    instruction: str,
    template: str = CANONICAL_SYSTEM_PROMPT_TEMPLATE,
) -> str:
    """Render the canonical SPAR system prompt with an optional ENVIRONMENT block and task."""
    env_clean = environment_prompt.strip()
    section = f"## ENVIRONMENT\n\n{env_clean}\n\n" if env_clean else ""
    return template.replace("{environment}", section).replace("{instruction}", instruction.strip())


def round_display_state(state: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Round measured quantities to 0.1 cm (translation/width) and 0.01 rad (Euler angles)."""
    out: dict[str, dict[str, float]] = {}
    for part, vals in state.items():
        d: dict[str, float] = {}
        for k, v in vals.items():
            nd = 2 if k in ("roll", "pitch", "yaw") else 1
            rv = round(float(v), nd)
            d[k] = 0.0 if rv == 0.0 else rv
        out[part] = d
    return out


def encode_rgb_data_url(rgb_array: Any, quality: int = 90) -> str:
    """Encode a uint8 RGB array or PIL Image into a JPEG base64 data URL."""
    img = rgb_array if isinstance(rgb_array, Image.Image) else Image.fromarray(rgb_array)
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_bpe_safe_json_header(schema: dict[str, tuple[str, ...]] | None) -> str:
    """Build deterministic JSON prefill ending strictly at ``:`` without trailing space."""
    if not schema:
        return "```json\n{"
    first_part = next(iter(schema.keys()))
    first_key = schema[first_part][0]
    return f'```json\n{{"{first_part}": {{"{first_key}":'


def parse_and_validate_action(text: str, schema: dict[str, tuple[str, ...]]) -> dict[str, dict[str, float]]:
    """Parse the final fenced JSON block and strictly validate every part and finite scalar."""
    clean = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
    matches = JSON_BLOCK_PATTERN.findall(clean)
    if matches:
        raw_str = matches[-1]
    else:
        raw_str = clean
        if "{" in raw_str and "}" in raw_str:
            raw_str = raw_str[raw_str.find("{") : raw_str.rfind("}") + 1]
        else:
            raise ValueError(f"No fenced JSON action block in response: {text[-240:]!r}")

    raw = json.loads(raw_str)
    if not isinstance(raw, dict) or set(raw) != set(schema):
        got = list(raw) if isinstance(raw, dict) else type(raw).__name__
        raise ValueError(f"Action parts mismatch: got {got}, expected {list(schema)}")

    out: dict[str, dict[str, float]] = {}
    for part, keys in schema.items():
        sub = raw[part]
        if not isinstance(sub, dict) or set(sub) != set(keys):
            raise ValueError(f"Part {part!r} keys mismatch: got {sub}, expected {keys}")
        part_d: dict[str, float] = {}
        for k in keys:
            v = sub[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(float(v)) <= sys.float_info.max:
                raise ValueError(f"{part}.{k} must be a finite number, got {v!r}")
            part_d[k] = float(v)
        out[part] = part_d
    return out


class OpenAIVLLMActionClient:
    """Stateful closed-loop multi-turn session against an OpenAI-compatible vLLM endpoint."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        environment_prompt: str,
        instruction: str,
        schema: dict[str, tuple[str, ...]],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 512,
        enable_thinking: bool = False,
        prefill_json_header: bool = True,
        uuid_image_cache: bool = True,
        compaction: AnchoredCompactionConfig | None = None,
        jpeg_quality: int = 90,
        timeout_s: float = 120.0,
        episode_id: str | None = None,
        api_key: str = "unused",
        record_invalid_turns: bool = True,
    ) -> None:
        base = base_url.rstrip("/")
        self.endpoint = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
        self.model_name = model_name
        self.schema = schema
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.enable_thinking = bool(enable_thinking)
        self.prefill_json_header = bool(prefill_json_header) and not self.enable_thinking
        self.uuid_image_cache = bool(uuid_image_cache)
        self.compaction = compaction
        self.jpeg_quality = int(jpeg_quality)
        self.timeout_s = float(timeout_s)
        self.episode_id = episode_id or f"ep_{time.time_ns()}"
        self.api_key = api_key
        self.record_invalid_turns = record_invalid_turns
        self.det_prefix = build_bpe_safe_json_header(schema) if self.prefill_json_header else ""

        self.system_prompt = format_robot_system_prompt(environment_prompt, instruction)
        self.last_response_text: str | None = None
        self._turns: list[dict[str, Any]] = []
        self._active_visual_turns: set[int] = set()

    @property
    def turn_idx(self) -> int:
        return len(self._turns)

    def _build_request_messages(
        self,
        new_user_content: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if self.compaction is not None and should_compact_history(self.turn_idx, self.compaction):
            self._active_visual_turns = set(select_retained_visual_turns(self.turn_idx, self.compaction))
        else:
            for i in range(len(self._turns)):
                if self.compaction is None:
                    self._active_visual_turns.add(i)

        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        for idx, rec in enumerate(self._turns):
            keep_imgs = self.compaction is None or idx in self._active_visual_turns
            if keep_imgs:
                if self.uuid_image_cache:
                    slim = []
                    for blk in rec["user_full"]:
                        if blk.get("type") == "image_url" and "uuid" in blk:
                            slim.append({"type": "image_url", "image_url": None, "uuid": blk["uuid"]})
                        else:
                            slim.append(blk)
                    messages.append({"role": "user", "content": slim})
                else:
                    messages.append({"role": "user", "content": rec["user_full"]})
            else:
                messages.append({"role": "user", "content": rec["user_compact"]})
            messages.append({"role": "assistant", "content": rec["assistant"]})

        messages.append({"role": "user", "content": new_user_content})
        if self.prefill_json_header:
            messages.append({"role": "assistant", "content": self.det_prefix})
        return messages

    def step(
        self,
        state: dict[str, dict[str, float]],
        camera_frames: Sequence[tuple[str, Any]],
        *,
        reminder: str = DEFAULT_TURN_REMINDER,
    ) -> tuple[dict[str, dict[str, float]], str, dict[str, Any]]:
        """Send observation + frames to vLLM and return ``(action, raw_text, stats)``."""
        self.last_response_text = None
        t0 = time.perf_counter()
        disp = round_display_state(state)
        compact_text = json.dumps(disp) + "\n\n" + reminder
        content: list[dict[str, Any]] = [{"type": "text", "text": compact_text}]
        for ci, (cam_name, rgb) in enumerate(camera_frames):
            content.append({"type": "text", "text": f"[{cam_name}]"})
            img_blk: dict[str, Any] = {
                "type": "image_url",
                "image_url": {"url": encode_rgb_data_url(rgb, self.jpeg_quality)},
            }
            if self.uuid_image_cache:
                img_blk["uuid"] = f"{self.episode_id}_t{self.turn_idx}_c{ci}"
            content.append(img_blk)

        req_messages = self._build_request_messages(content)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": req_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if self.temperature > 0.0:
            payload["top_p"] = self.top_p
        if self.prefill_json_header:
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
            payload["stop"] = ["```"]
            payload["include_stop_str_in_output"] = True

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        msg = body["choices"][0]["message"]
        gen_text = msg.get("content") or ""
        full_text = (self.det_prefix + gen_text) if self.prefill_json_header else gen_text
        self.last_response_text = full_text
        wall_ms = (time.perf_counter() - t0) * 1000.0

        usage = body.get("usage") or {}
        ptd = usage.get("prompt_tokens_details") or {}
        stats = {
            "latency_ms": wall_ms,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": int(ptd.get("cached_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "prefill_used": self.prefill_json_header,
        }
        if reasoning := (msg.get("reasoning") or msg.get("reasoning_content")):
            stats["reasoning"] = reasoning

        action = None
        try:
            action = parse_and_validate_action(full_text, self.schema)
        finally:
            # Evaluators can inspect a failed turn. A live session can retry it instead.
            if action is not None or self.record_invalid_turns:
                self._active_visual_turns.add(self.turn_idx)
                self._turns.append(
                    {"user_full": content, "user_compact": compact_text, "assistant": full_text}
                )
        return action, full_text, stats


def __getattr__(name: str):
    if name == "Rtx5090DFastActionEngine":
        from spar.edge_5090d.fast_action_engine import Rtx5090DFastActionEngine

        return Rtx5090DFastActionEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
