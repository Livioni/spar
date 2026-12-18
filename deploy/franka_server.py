"""Franka Cartesian policy API backed by a local SPAR vLLM instance."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import os
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.client import HTTPException as HTTPTransportError
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from spar.inference import AnchoredCompactionConfig, OpenAIVLLMActionClient
from spar.protocol import DEFAULT_COORDINATE_CONVENTION
from spar.rl_engine.envs.libero.controller import MotionController

MODEL_NAME = os.environ.get("SPAR_MODEL_NAME", "SPAR-9B-RL-LIBERO-Fast")
MODEL_DIR = os.environ.get("MODEL_DIR")
BACKEND_URL = f"http://127.0.0.1:{int(os.environ.get('VLLM_PORT', '18236'))}/v1"
LOG = logging.getLogger("uvicorn.error")
RECOVERY = "When the GPU is free, restart the Franka API with its original launcher."

CameraRole = Literal["agentview", "wrist"]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)]
EncodedJPEG = Annotated[str, Field(min_length=1, max_length=8 * 1024 * 1024)]
CartesianPose = Annotated[
    list[float],
    Field(
        min_length=16, max_length=16,
        description="Column-major 4x4 end-effector pose in the Franka base frame, with translation in metres.",
    ),
]


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Cameras(WireModel):
    """Physical view descriptions, in the order presented to the policy."""

    agentview: Description
    wrist: Description | None = None


class CreateSession(WireModel):
    instruction: Description
    cameras: Cameras


class ArmPose(WireModel):
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float


class Gripper(WireModel):
    width: float


class DeltaAction(WireModel):
    """SPAR deltas in the Franka base frame. Translation and gap in cm, additive RPY in rad."""

    arm: ArmPose
    gripper: Gripper


class FrankaState(WireModel):
    O_T_EE: CartesianPose
    gripper_width_m: float = Field(ge=0, description="Measured distance between the fingers in metres.")

    @model_validator(mode="after")
    def validate_measurement(self) -> FrankaState:
        pose = np.reshape(self.O_T_EE, (4, 4), order="F")
        rotation = pose[:3, :3]
        if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
            raise ValueError("Expected a column-major homogeneous transform with last row [0, 0, 0, 1]")
        if (
            np.abs(rotation).max() > 1.00001
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or np.linalg.det(rotation) <= 0
        ):
            raise ValueError("O_T_EE must contain a right-handed orthonormal rotation")
        lengths_m = [*self.O_T_EE[12:15], self.gripper_width_m]
        if not all(math.isfinite(length * 100) for length in lengths_m):
            raise ValueError("Measured lengths exceed the supported centimetre range")
        return self

    def policy_state(self) -> dict[str, dict[str, float]]:
        pose = np.reshape(self.O_T_EE, (4, 4), order="F")
        rpy = MotionController._matrix_to_rpy(pose[:3, :3])
        position_cm = pose[:3, 3] * 100
        arm = dict(zip(MotionController.SCHEMA["arm"], [*position_cm, *rpy]))
        return {"arm": arm, "gripper": {"width": self.gripper_width_m * 100}}


class FrankaTarget(WireModel):
    """Absolute EE pose for the local trajectory controller and the parallel gripper command."""

    O_T_EE: CartesianPose
    gripper: Literal["open", "close", "hold"]


def franka_target(state: FrankaState, delta: DeltaAction) -> FrankaTarget:
    pose = np.reshape(state.O_T_EE, (4, 4), order="F")
    arm = delta.arm
    pose[:3, 3] += np.array([arm.x, arm.y, arm.z]) / 100
    if arm.roll or arm.pitch or arm.yaw:
        # LIBERO adds roll/pitch/yaw separately to the unrounded measurement before reconstructing Rz Ry Rx.
        rpy = MotionController._matrix_to_rpy(pose[:3, :3])
        pose[:3, :3] = MotionController._rpy_to_matrix(rpy + [arm.roll, arm.pitch, arm.yaw])
    if delta.gripper.width > 0:
        command = "open"
    elif delta.gripper.width < 0:
        command = "close"
    else:
        command = "hold"
    return FrankaTarget(O_T_EE=pose.flatten(order="F").tolist(), gripper=command)


class Observation(WireModel):
    """Measured tool pose and finger gap, with one raw base64 JPEG for each session camera."""

    step_id: int = Field(ge=0)
    state: FrankaState
    images: dict[CameraRole, EncodedJPEG]


class SessionInfo(WireModel):
    session_id: str


class Prediction(SessionInfo):
    """The policy delta and its corresponding Franka target for the submitted measurement."""

    step_id: int
    delta_action: DeltaAction
    target: FrankaTarget
    latency_ms: float


@dataclass
class Session:
    info: SessionInfo
    cameras: tuple[str, ...]
    client: OpenAIVLLMActionClient
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_digest: bytes | None = None
    last_result: Prediction | None = None


def decode_jpeg(encoded: str, role: str) -> Image.Image:
    try:
        data = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as frame:
            if frame.width * frame.height > 16_000_000:
                raise ValueError("image exceeds 16 megapixels")
            frame.thumbnail((512, 512), Image.Resampling.LANCZOS)
            return frame.convert("RGB")
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, f"{role} must be a valid base64 JPEG of at most 16 megapixels") from error


def check_model() -> None:
    with urllib.request.urlopen(f"{BACKEND_URL}/models", timeout=3) as response:
        models = json.load(response)["data"]
    model = next((entry for entry in models if entry["id"] == MODEL_NAME), None)
    if model is None:
        raise ValueError(f"Model {MODEL_NAME} missing from {BACKEND_URL}/models")
    if MODEL_DIR:
        root = model.get("root")
        if not root or Path(root).resolve() != Path(MODEL_DIR).resolve():
            raise ValueError(f"{MODEL_NAME} reports checkpoint {root!r}, expected {MODEL_DIR!r}")


def unavailable(error: Exception) -> HTTPException:
    LOG.warning("SPAR backend unavailable at %s (%s). %s", BACKEND_URL, error, RECOVERY)
    return HTTPException(503, "SPAR backend unavailable. Check /readyz on the H800.")


def create_app() -> FastAPI:
    app = FastAPI(title="SPAR Franka single-arm policy", version="1.0")
    sessions: dict[str, Session] = {}
    registry_lock = threading.Lock()

    @contextmanager
    def locked_session(session_id: str):
        # Release the registry lock before waiting for a potentially slow inference.
        with registry_lock:
            session = sessions.get(session_id)
        if session is None:
            raise HTTPException(404, "Unknown session")
        with session.lock:
            with registry_lock:
                if session_id not in sessions:
                    raise HTTPException(404, "Session was closed")
            yield session

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        # Raw inputs can contain entire JPEGs or non-JSON floats such as NaN.
        errors = [{k: e[k] for k in ("loc", "msg", "type")} for e in error.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.get("/readyz")
    def ready():
        try:
            check_model()
        except (OSError, HTTPTransportError, ValueError, KeyError, TypeError) as error:
            raise unavailable(error) from error
        return {"status": "ready", "model": MODEL_NAME}

    @app.post("/v1/sessions", status_code=201)
    def open_session(body: CreateSession) -> SessionInfo:
        info = SessionInfo(session_id=uuid4().hex)
        cameras = body.cameras.model_dump(exclude_none=True)
        environment = "\n".join([
            f"- arm and gripper refer to the Franka end effector and parallel gripper. {DEFAULT_COORDINATE_CONVENTION}.",
            *(f"- {name}: {description}" for name, description in cameras.items()),
        ])
        client = OpenAIVLLMActionClient(
            BACKEND_URL, MODEL_NAME, environment, body.instruction, MotionController.SCHEMA,
            episode_id=info.session_id, temperature=0.0, max_tokens=160,
            enable_thinking=False, prefill_json_header=True, compaction=AnchoredCompactionConfig(),
            # Resend retained images locally so a vLLM cache eviction or restart is recoverable.
            uuid_image_cache=False, record_invalid_turns=False,
        )
        with registry_lock:
            sessions[info.session_id] = Session(info, tuple(cameras), client)
        return info

    @app.post("/v1/sessions/{session_id}/steps")
    def predict(session_id: str, body: Observation) -> Prediction:
        """Start at step 0. Replay the same last observation to recover a lost response."""

        with locked_session(session_id) as session:
            if set(body.images) != set(session.cameras):
                raise HTTPException(422, f"Expected images for {', '.join(session.cameras)}")
            # Canonical key order makes equivalent JSON requests identical across encoders.
            digest = hashlib.sha256(
                json.dumps(body.model_dump(), sort_keys=True, separators=(",", ":")).encode()
            ).digest()
            last = session.last_result
            if last is not None and last.step_id == body.step_id and digest == session.last_digest:
                return last
            if body.step_id != session.client.turn_idx:
                raise HTTPException(409, f"Expected step_id {session.client.turn_idx}")
            frames = [(name, decode_jpeg(body.images[name], name)) for name in session.cameras]
            try:
                action, _, stats = session.client.step(body.state.policy_state(), frames)
            except urllib.error.HTTPError as error:
                if error.code in (404, 429) or error.code >= 500:
                    raise unavailable(error) from error
                LOG.warning("SPAR inference rejected with HTTP %d: %.600s", error.code, error.read(600))
                raise HTTPException(502, f"SPAR backend rejected the inference request (HTTP {error.code})") from error
            except (OSError, HTTPTransportError) as error:
                raise unavailable(error) from error
            except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as error:
                LOG.warning("Invalid model response for session %s step %s: %s", session_id, body.step_id, error)
                raise HTTPException(502, "Invalid SPAR model output") from error
            delta = DeltaAction.model_validate(action)
            result = Prediction(
                **session.info.model_dump(), step_id=body.step_id,
                delta_action=delta, target=franka_target(body.state, delta),
                latency_ms=stats["latency_ms"],
            )
            session.last_digest, session.last_result = digest, result
            return result

    @app.delete("/v1/sessions/{session_id}", status_code=204)
    def close_session(session_id: str) -> Response:
        with locked_session(session_id), registry_lock:
            del sessions[session_id]
        return Response(status_code=204)

    return app
