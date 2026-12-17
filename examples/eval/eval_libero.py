#!/usr/bin/env python3
"""Closed-loop LIBERO / LIBERO-Plus / LIBERO-Pro evaluation client for SPAR.

Supports:
  - ``--backend http``   : Connects to any OpenAI-compatible vLLM endpoint (e.g. ``serve_5090d.sh``)
  - ``--backend inproc`` : Direct in-process ``vllm.LLM`` execution (supports RTX 5090D megakernels)
  - ``--sim-python``     : Optional isolated simulator Python executable (e.g. Python 3.10 LIBERO env
                           while the policy client runs in Python 3.12 vLLM) + optional ``--mesa-dir``
                           for headless CPU Mesa ``llvmpipe`` rendering.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Self-contained LIBERO MotionController (7-DoF Panda OSC setpoint law)
# ---------------------------------------------------------------------------
class LiberoMotionController:
    """Executes one SPAR relative setpoint action on LIBERO's Franka Panda via OSC PD control."""

    SCHEMA: dict[str, tuple[str, ...]] = {
        "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "gripper": ("width",),
    }
    DECIMAL_N_BY_QUANTITY = {"x": 1, "y": 1, "z": 1, "roll": 2, "pitch": 2, "yaw": 2, "width": 1}
    POS_DELTA_M = 0.05
    ROT_DELTA_RAD = 0.5
    GRIP_RATE = 0.25
    GRIP_SPAN_CM = 8.0
    LEAD_S = 0.04
    SPAN_M = 0.015
    SPAN_RAD = 0.15
    DECOUPLE_DAMPING = 0.1
    DECOUPLE_MAX = 0.5
    DECOUPLE_JOINT_MARGIN_RAD = 0.2
    DECOUPLE_ROT_ERR_RAD = 0.1
    POS_TOL_M = 0.003
    ROT_TOL_RAD = 0.02
    REST_MPS = 0.03
    REST_RADPS = 0.15
    GRIP_STILL_M = 0.0005
    GRIP_TOL_CM = 0.5
    PROGRESS_M = 0.001
    PROGRESS_RAD = 0.005
    BLOCKED_STEP_N = 2
    STALL_STEP_N = 6
    MAX_ACTION_STEP_N = 100
    GIMBAL_LOCK_TOL = 1e-9

    def __init__(self, scene: Any, observation: dict[str, np.ndarray], action: dict[str, Any]) -> None:
        import robosuite.utils.transform_utils as T

        self.scene = scene
        self.gripper = scene.robots[0].gripper

        targets = self._measured_quantities(scene, observation)
        for quantity, change in action["arm"].items():
            targets[quantity] += float(change)

        base_pos, base_rot = self._base(scene)
        self.pos_target = base_pos + base_rot @ (np.array([targets["x"], targets["y"], targets["z"]]) / 100.0)
        self.quat_target = T.mat2quat(
            base_rot @ self._rpy_to_matrix([targets["roll"], targets["pitch"], targets["yaw"]])
        )

        width_change = float(action["gripper"]["width"])
        self.opening_target = float(np.sign(width_change)) if width_change != 0.0 else None
        self.width_target = (
            None if self.opening_target is None else self.GRIP_SPAN_CM * (self.opening_target + 1.0) / 2.0
        )

        self.observation = observation
        self.pos, self.quat, self.gap = self._tool(observation)
        self.vel, self.ang_vel = self._velocity()
        self.least_pos_err = self.least_rot_err = math.inf
        self.stall_step_n = self.slow_stall_step_n = 0
        self.is_stopping = False

    def move(
        self,
        budget: int,
        on_step: Callable[[dict[str, np.ndarray], np.ndarray, float, bool], None] | None = None,
    ) -> tuple[dict[str, np.ndarray], list[list[float]], list[float], bool, str]:
        actions: list[list[float]] = []
        rewards: list[float] = []
        for _ in range(min(self.MAX_ACTION_STEP_N, budget)):
            native_action = np.concatenate([self._arm_offsets(), [self._grip_direction()]])
            self.observation, reward, done, _ = self.scene.step(native_action)
            actions.append(native_action.tolist())
            rewards.append(float(reward))
            if on_step is not None:
                on_step(self.observation, native_action, reward, done)
            if done:
                return self.observation, actions, rewards, True, "done"
            outcome = self._step_outcome()
            if outcome is not None:
                return self.observation, actions, rewards, False, outcome
        done = len(actions) >= budget
        return self.observation, actions, rewards, done, "budget" if done else "timeout"

    @classmethod
    def state(cls, scene: Any, observation: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
        values = cls._measured_quantities(scene, observation)
        return {
            part: {
                quantity: round(float(values[quantity]), cls.DECIMAL_N_BY_QUANTITY[quantity]) + 0.0
                for quantity in quantities
            }
            for part, quantities in cls.SCHEMA.items()
        }

    def _arm_offsets(self) -> np.ndarray:
        rot_err = self._rotation(self.quat_target, self.quat)
        twist = np.concatenate([self.vel, self.ang_vel])
        span = np.array([self.SPAN_M] * 3 + [self.SPAN_RAD] * 3)
        offsets = np.clip(
            (np.concatenate([self.pos_target - self.pos, rot_err]) - self.LEAD_S * twist) / span, -1.0, 1.0
        )
        if np.linalg.norm(rot_err) > self.DECOUPLE_ROT_ERR_RAD or self._joint_margin() < self.DECOUPLE_JOINT_MARGIN_RAD:
            return offsets
        return self._decouple(offsets, twist)

    def _joint_margin(self) -> float:
        robot = self.scene.robots[0]
        sim = self.scene.sim
        joint_positions = sim.data.qpos[robot._ref_joint_pos_indexes]
        lower_limits, upper_limits = sim.model.jnt_range[robot._ref_joint_indexes].T
        return float(np.min(np.minimum(joint_positions - lower_limits, upper_limits - joint_positions)))

    def _decouple(self, offsets: np.ndarray, twist: np.ndarray) -> np.ndarray:
        from robosuite.utils.control_utils import opspace_matrices

        ctrl = self.scene.robots[0].controller
        if not getattr(ctrl, "uncoupling", False):
            return offsets
        lambda_full, lambda_pos, lambda_ori, _ = opspace_matrices(ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori)
        block_inertia = np.zeros((6, 6))
        block_inertia[:3, :3], block_inertia[3:, 3:] = lambda_pos, lambda_ori
        scale = np.array([self.POS_DELTA_M] * 3 + [self.ROT_DELTA_RAD] * 3)
        coupling = np.linalg.solve(lambda_full, block_inertia) * (scale[None, :] / scale[:, None])
        coupling_inverse = np.linalg.solve(coupling.T @ coupling + self.DECOUPLE_DAMPING**2 * np.eye(6), coupling.T)
        decoupled_offsets = coupling_inverse @ offsets + float(ctrl.kd[0] / ctrl.kp[0]) * (
            np.eye(6) - coupling_inverse
        ) @ (twist / scale)
        correction = np.clip(decoupled_offsets - offsets, -self.DECOUPLE_MAX, self.DECOUPLE_MAX)
        return np.clip(offsets + correction, -1.0, 1.0)

    def _grip_direction(self) -> float:
        if self.opening_target is None:
            return 0.0
        opening = self._opening()
        if opening > self.opening_target + self.GRIP_RATE / 2:
            return 1.0
        if opening < self.opening_target - self.GRIP_RATE / 2:
            return -1.0
        return 0.0

    def _step_outcome(self) -> str | None:
        previous_gap = self.gap
        self.pos, self.quat, self.gap = self._tool(self.observation)
        self.vel, self.ang_vel = self._velocity()

        pos_err = float(np.linalg.norm(self.pos_target - self.pos))
        rot_err = float(np.linalg.norm(self._rotation(self.quat_target, self.quat)))
        is_slow = np.linalg.norm(self.vel) < self.REST_MPS and np.linalg.norm(self.ang_vel) < self.REST_RADPS

        fingers_done = (
            self.width_target is None
            or abs(self.gap - previous_gap) < self.GRIP_STILL_M
            or abs(self.gap * 100.0 - self.width_target) < self.GRIP_TOL_CM
        )
        opening_reached = self.opening_target is None or abs(self._opening() - self.opening_target) < self.GRIP_RATE / 2
        is_at_rest = is_slow and fingers_done and opening_reached
        arm_reached = pos_err < self.POS_TOL_M and rot_err < self.ROT_TOL_RAD

        if is_at_rest and (arm_reached or self.is_stopping):
            return "stopped" if self.is_stopping else "reached"
        if self.is_stopping:
            return None

        if (
            arm_reached
            or pos_err < self.least_pos_err - self.PROGRESS_M
            or rot_err < self.least_rot_err - self.PROGRESS_RAD
        ):
            self.least_pos_err, self.least_rot_err = min(self.least_pos_err, pos_err), min(self.least_rot_err, rot_err)
            self.stall_step_n = self.slow_stall_step_n = 0
        else:
            self.stall_step_n += 1
            self.slow_stall_step_n = self.slow_stall_step_n + 1 if is_slow else 0

        if not arm_reached and (
            self.slow_stall_step_n >= self.BLOCKED_STEP_N or self.stall_step_n >= self.STALL_STEP_N
        ):
            self.is_stopping = True
            self.pos_target, self.quat_target = self.pos.copy(), self.quat.copy()
            if is_at_rest:
                return "stopped"
        return None

    @classmethod
    def _measured_quantities(cls, scene: Any, observation: dict[str, np.ndarray]) -> dict[str, float]:
        import robosuite.utils.transform_utils as T

        base_pos, base_rot = cls._base(scene)
        tool_pos, tool_quat, gap = cls._tool(observation)
        pos = base_rot.T @ (tool_pos - base_pos) * 100.0
        rpy = cls._matrix_to_rpy(base_rot.T @ T.quat2mat(tool_quat))
        values = dict(zip(cls.SCHEMA["arm"], [*pos, *rpy]))
        values["width"] = gap * 100.0
        return values

    @staticmethod
    def _base(scene: Any) -> tuple[np.ndarray, np.ndarray]:
        sim = scene.sim
        body = sim.model.body_name2id("robot0_base")
        return sim.data.body_xpos[body].copy(), sim.data.body_xmat[body].reshape(3, 3).copy()

    def _velocity(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self.scene.sim
        site = self.scene.robots[0].controller.eef_name
        return (
            np.array(sim.data.get_site_xvelp(site), dtype=np.float64),
            np.array(sim.data.get_site_xvelr(site), dtype=np.float64),
        )

    def _opening(self) -> float:
        return float(self.gripper.current_action[0])

    @staticmethod
    def _tool(observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        return (
            np.array(observation["robot0_eef_pos"], dtype=np.float64),
            np.array(observation["robot0_eef_quat"], dtype=np.float64),
            float(observation["robot0_gripper_qpos"][0] - observation["robot0_gripper_qpos"][1]),
        )

    @staticmethod
    def _rotation(quat_to: np.ndarray, quat_from: np.ndarray) -> np.ndarray:
        import robosuite.utils.transform_utils as T

        quat = T.quat_multiply(quat_to, T.quat_inverse(quat_from))
        if quat[3] < 0.0:
            quat = -quat
        return T.quat2axisangle(quat)

    @staticmethod
    def _rpy_to_matrix(rpy: list[float]) -> np.ndarray:
        cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
        cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
        cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    @classmethod
    def _matrix_to_rpy(cls, rot: np.ndarray) -> np.ndarray:
        sp = min(1.0, max(-1.0, -float(rot[2, 0])))
        if abs(sp) < 1.0 - cls.GIMBAL_LOCK_TOL:
            return np.array([math.atan2(rot[2, 1], rot[2, 2]), math.asin(sp), math.atan2(rot[1, 0], rot[0, 0])])
        return np.array([0.0, math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])])


LIBERO_ENV_PROMPT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, "
    "+x points toward the bottom of the image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, "
    "+x points toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, "
    "the task is not done yet."
)

MAX_STEP_N_BY_SUITE: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 600,
    "libero_90": 400,
}


# ---------------------------------------------------------------------------
# 2. Local / Subprocess Simulator Engine
# ---------------------------------------------------------------------------
class EpisodeRecorder:
    """Record synchronized agentview (left) and wrist (right) video alongside the control steps."""

    CAMERAS = ("agentview", "robot0_eye_in_hand")
    VIEW_SIZE = 256

    def __init__(self, directory: Path, scene: Any) -> None:
        from robosuite import macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

        self.scene = scene
        # The policy simulator suppresses camera observations between decisions.
        self.render = scene.sim.render
        self.convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        self.frame = 0
        self.turn: int | None = None
        video_size = f"{len(self.CAMERAS) * self.VIEW_SIZE}x{self.VIEW_SIZE}"
        self.encoder = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", video_size,
             "-framerate", str(scene.env.control_freq), "-i", "pipe:0", "-an",
             "-c:v", "libx264", "-threads", "1", "-preset", "veryfast", "-crf", "21",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(directory / "rollout.mp4")],
            stdin=subprocess.PIPE,
        )
        self.log = (directory / "steps.jsonl").open("w", buffering=1, encoding="utf-8")

    def record(
        self,
        observation: dict[str, np.ndarray],
        action: np.ndarray | None = None,
        reward: float | None = None,
        done: bool = False,
    ) -> None:
        views = []
        for camera in self.CAMERAS:
            rgb = self.render(camera_name=camera, width=self.VIEW_SIZE, height=self.VIEW_SIZE)
            views.append(rgb[::self.convention][::-1, ::-1])
        frame = np.concatenate(views, axis=1)
        assert self.encoder.stdin is not None
        self.encoder.stdin.write(frame.tobytes())
        row = {
            "frame": self.frame, "turn": self.turn,
            "phase": "policy" if self.turn is not None else ("reset" if action is None else "settle"),
            "state": LiberoMotionController.state(self.scene, observation),
            "native_action": None if action is None else action.tolist(),
            "reward": None if reward is None else float(reward), "env_done": bool(done),
        }
        self.log.write(json.dumps(row) + "\n")
        self.frame += 1

    def close(self) -> None:
        try:
            assert self.encoder.stdin is not None
            self.encoder.stdin.close()
        finally:
            self.log.close()
            if self.encoder.wait() != 0:
                raise RuntimeError("ffmpeg failed to finish the LIBERO episode video")


class LocalLiberoSim:
    """In-process MuJoCo + LIBERO simulator wrapper."""

    MIRRORED_SIDE = {"left": "right", "right": "left"}
    OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
    STAB_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

    def __init__(self, libero_repo: str = "", camera_size: int = 512) -> None:
        if libero_repo:
            repo_p = Path(libero_repo).resolve()
            if str(repo_p) not in sys.path:
                sys.path.insert(0, str(repo_p))
            lib_root = repo_p / "libero/libero"
            if lib_root.is_dir() and not os.environ.get("LIBERO_CONFIG_PATH"):
                cfg_dir = Path(tempfile.mkdtemp(prefix="spar_libero_cfg_"))
                (cfg_dir / "config.yaml").write_text(
                    f"benchmark_root: {lib_root}\n"
                    f"bddl_files: {lib_root}/bddl_files\n"
                    f"init_states: {lib_root}/init_files\n"
                    f"datasets: {lib_root}/datasets\n"
                    f"assets: {lib_root}/assets\n",
                    encoding="utf-8",
                )
                os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)

        import mujoco  # noqa: F401
        import robosuite.utils.binding_utils  # noqa: F401
        from libero.libero.benchmark import get_benchmark_dict
        from libero.libero.envs import OffScreenRenderEnv

        self._get_benchmark_dict = get_benchmark_dict
        self._OffScreenRenderEnv = OffScreenRenderEnv
        self.camera_size = int(camera_size)
        self.benchmarks: dict[str, Any] = {}
        self.scene: Any = None
        self.observation: dict[str, Any] | None = None
        self.max_step_n = 300
        self.executed_total = 0
        self.recorder: EpisodeRecorder | None = None
        self._render_cache: dict[tuple, Any] = {}

    def _noop_render(
        self, width=None, height=None, *, camera_name=None, depth=False, mode="offscreen", device_id=-1, segmentation=False
    ):
        h, w = height or 1, width or 1
        key = (h, w, depth)
        res = self._render_cache.get(key)
        if res is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            res = (frame, np.zeros((h, w), dtype=np.float32)) if depth else frame
            self._render_cache[key] = res
        return res

    @contextmanager
    def _no_render(self, sc: Any):
        orig = sc.sim.render
        sc.sim.render = self._noop_render
        try:
            yield
        finally:
            sc.sim.render = orig

    @contextmanager
    def _permissive_load(self):
        import torch

        orig = torch.load

        @functools.wraps(orig)
        def _load(*a, **kw):
            kw.setdefault("weights_only", False)
            return orig(*a, **kw)

        torch.load = _load
        try:
            yield
        finally:
            torch.load = orig

    def num_tasks(self, suite: str) -> int:
        bm = self.benchmarks.get(suite)
        if bm is None:
            bm = self.benchmarks[suite] = self._get_benchmark_dict()[suite]()
        return int(bm.get_num_tasks())

    def open_episode(self, suite: str, task_id: int, trial_id: int, record_dir: str = "") -> dict[str, Any]:
        self.finish_recording()
        if self.scene is not None:
            self.scene.close()
            self.scene = None
        bm = self.benchmarks.get(suite)
        if bm is None:
            bm = self.benchmarks[suite] = self._get_benchmark_dict()[suite]()
        bddl_file = bm.get_task_bddl_file_path(task_id)
        with self._permissive_load():
            init_states = bm.get_task_init_states(task_id)
        init_state = init_states[trial_id % len(init_states)]

        self.scene = self._OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=self.camera_size,
            camera_widths=self.camera_size,
            hard_reset=False,
        )
        self.scene.seed(7)
        self.scene.reset()
        initial_obs = self.scene.set_init_state(init_state)
        if record_dir:
            self.recorder = EpisodeRecorder(Path(record_dir), self.scene)
            self.recorder.record(initial_obs)
        with self._no_render(self.scene):
            for _ in range(9):
                obs, reward, done, _ = self.scene.step(self.STAB_ACTION)
                if self.recorder:
                    self.recorder.record(obs, self.STAB_ACTION, reward, done)
        self.observation, reward, done, _ = self.scene.step(self.STAB_ACTION)
        if self.recorder:
            self.recorder.record(self.observation, self.STAB_ACTION, reward, done)
        self.max_step_n = MAX_STEP_N_BY_SUITE.get(suite, 300)
        self.executed_total = 0

        instr = re.sub(
            r"\b(left|right)\b",
            lambda m: self.MIRRORED_SIDE[m.group(1)],
            str(bm.get_task(task_id).language),
        )
        return {
            "state": LiberoMotionController.state(self.scene, self.observation),
            "frames": self._extract_frames(self.observation),
            "instruction": instr,
            "done": False,
            "success": False,
            "executed": 0,
            "outcome": None,
        }

    def step(self, action: dict[str, dict[str, float]]) -> dict[str, Any]:
        rem_budget = self.max_step_n - self.executed_total
        if rem_budget <= 0:
            return {
                "state": LiberoMotionController.state(self.scene, self.observation),
                "frames": None,
                "done": True,
                "success": False,
                "executed": 0,
                "outcome": "budget",
            }
        if self.recorder:
            self.recorder.turn = 0 if self.recorder.turn is None else self.recorder.turn + 1
        with self._no_render(self.scene):
            self.observation, actions, rewards, done, outcome = LiberoMotionController(
                self.scene, self.observation, action
            ).move(rem_budget, self.recorder.record if self.recorder else None)
        self.executed_total += len(actions)
        if self.executed_total >= self.max_step_n:
            done = True
        success = bool(done) and sum(float(r) for r in rewards) > 0.0
        frames = None
        if not done:
            if len(actions) > 0:
                self.observation = self.scene.env._get_observations(force_update=True)
            frames = self._extract_frames(self.observation)
        final_state = LiberoMotionController.state(self.scene, self.observation) if self.recorder or not done else None
        if done:
            self.scene.close()
            self.scene = None
        return {
            "state": final_state,
            "frames": frames,
            "done": bool(done),
            "success": bool(success),
            "executed": len(actions),
            "outcome": outcome,
        }

    def finish_recording(self) -> None:
        if self.recorder:
            recorder, self.recorder = self.recorder, None
            recorder.close()

    def close(self) -> None:
        self.finish_recording()
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def _extract_frames(self, obs: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
        im0 = np.ascontiguousarray(obs[self.OBS_KEYS[0]][::-1, ::-1], dtype=np.uint8)
        im1 = np.ascontiguousarray(obs[self.OBS_KEYS[1]][::-1, ::-1], dtype=np.uint8)
        return [("agentview", im0), ("wrist", im1)]


def run_sim_worker(libero_repo: str, shm_dir: Path, camera_size: int) -> None:
    """Isolated JSON-RPC simulator worker (for cross-Python LIBERO execution)."""
    proto_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("EGL_PLATFORM", "device")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    os.environ.setdefault("XDG_RUNTIME_DIR", tempfile.mkdtemp(prefix="spar_xdg_"))

    sim = LocalLiberoSim(libero_repo=libero_repo, camera_size=camera_size)
    shm_dir.mkdir(parents=True, exist_ok=True)
    f0 = shm_dir / f"libero_sim_{os.getpid()}_cam0.npy"
    f1 = shm_dir / f"libero_sim_{os.getpid()}_cam1.npy"

    def serialize(resp: dict[str, Any]) -> dict[str, Any]:
        frames = resp.pop("frames", None)
        if frames is not None:
            np.save(f0, frames[0][1])
            np.save(f1, frames[1][1])
            resp["frame_paths"] = [str(f0), str(f1)]
        else:
            resp["frame_paths"] = None
        return resp

    proto_out.write(json.dumps({"ready": True}) + "\n")
    proto_out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req["cmd"]
        if cmd == "quit":
            sim.close()
            break
        elif cmd == "num_tasks":
            proto_out.write(json.dumps({"num_tasks": sim.num_tasks(req["suite"])}) + "\n")
            proto_out.flush()
        elif cmd == "open":
            resp = sim.open_episode(req["suite"], int(req["task_id"]), int(req["trial_id"]), req.get("record_dir", ""))
            proto_out.write(json.dumps(serialize(resp)) + "\n")
            proto_out.flush()
        elif cmd == "step":
            resp = sim.step(req["action"])
            proto_out.write(json.dumps(serialize(resp)) + "\n")
            proto_out.flush()
        elif cmd == "finish_recording":
            sim.finish_recording()
            proto_out.write("{}\n")
            proto_out.flush()


class SubprocessLiberoSim:
    """Client proxy talking to ``--worker-mode sim`` in an isolated Python/Mesa environment."""

    def __init__(self, sim_python: str, libero_repo: str, mesa_dir: str, shm_dir: Path, camera_size: int) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
        env["CUDA_VISIBLE_DEVICES"] = ""
        if mesa_dir:
            mp = Path(mesa_dir).resolve()
            env["LD_LIBRARY_PATH"] = f"{mp}/lib" + (
                os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
            )
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = f"{mp}/share/glvnd/egl_vendor.d/50_mesa.json"
            env["LIBGL_DRIVERS_PATH"] = f"{mp}/lib/dri"
            env["GALLIUM_DRIVER"] = "llvmpipe"
            env["LIBGL_ALWAYS_SOFTWARE"] = "1"
            env["LP_NUM_THREADS"] = "4"

        cmd = [
            sim_python,
            str(Path(__file__).resolve()),
            "--worker-mode",
            "sim",
            "--libero-repo",
            libero_repo,
            "--shm-dir",
            str(shm_dir),
            "--camera-size",
            str(camera_size),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        ready = self.proc.stdout.readline()  # type: ignore[union-attr]
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError(f"LIBERO sim worker failed to initialize: {ready!r}")

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        out = self.proc.stdout.readline()
        if not out:
            raise RuntimeError("LIBERO sim worker terminated unexpectedly")
        return json.loads(out)

    def num_tasks(self, suite: str) -> int:
        return int(self._call({"cmd": "num_tasks", "suite": suite})["num_tasks"])

    def open_episode(self, suite: str, task_id: int, trial_id: int, record_dir: str = "") -> dict[str, Any]:
        resp = self._call({"cmd": "open", "suite": suite, "task_id": task_id, "trial_id": trial_id, "record_dir": record_dir})
        return self._hydrate(resp)

    def step(self, action: dict[str, dict[str, float]]) -> dict[str, Any]:
        resp = self._call({"cmd": "step", "action": action})
        return self._hydrate(resp)

    def finish_recording(self) -> None:
        self._call({"cmd": "finish_recording"})

    @staticmethod
    def _hydrate(resp: dict[str, Any]) -> dict[str, Any]:
        fpaths = resp.pop("frame_paths", None)
        if fpaths:
            resp["frames"] = [("agentview", np.load(fpaths[0])), ("wrist", np.load(fpaths[1]))]
        else:
            resp["frames"] = None
        return resp

    def close(self) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------------------
# 3. Closed-Loop Evaluator
# ---------------------------------------------------------------------------
def _evaluate_episode(args, sim, inproc_engine, compaction, ep, directory: Path | None):
    from spar.inference.edge_engine import (
        OpenAIVLLMActionClient,
        format_robot_system_prompt,
    )

    obs = sim.open_episode(ep["suite"], ep["task_id"], ep["trial_id"], str(directory) if directory else "")
    instruction = obs["instruction"]
    ep_tag = f"{ep['suite']}_t{ep['task_id']}_tr{ep['trial_id']}_{uuid.uuid4().hex}"

    if args.backend == "http":
        client = OpenAIVLLMActionClient(
            base_url=args.base_url,
            model_name=args.served_name,
            environment_prompt=LIBERO_ENV_PROMPT,
            instruction=obs["instruction"],
            schema=LiberoMotionController.SCHEMA,
            temperature=args.temperature,
            max_tokens=160 if args.mode == "fast" else 512,
            enable_thinking=(args.mode == "think"),
            prefill_json_header=(args.mode == "fast" and args.prefill_json_header),
            uuid_image_cache=args.uuid_image_cache,
            compaction=compaction,
            episode_id=ep_tag,
        )
    else:
        assert inproc_engine is not None
        sys_prompt = format_robot_system_prompt(LIBERO_ENV_PROMPT, obs["instruction"])
        inproc_engine.reset_episode(sys_prompt, schema=LiberoMotionController.SCHEMA, episode_id=ep_tag)

    turn_latencies: list[float] = []
    parse_ok_count = 0
    total_exec = 0
    success = False
    done = False
    end_reason = "max_turns"

    log_context = (directory / "turns.jsonl").open("w", encoding="utf-8", buffering=1) if directory else nullcontext()
    with log_context as turn_log:
        for ti in range(args.max_turns):
            before = obs["state"]
            raw = None
            stats = {}
            try:
                if args.backend == "http":
                    action, raw, stats = client.step(obs["state"], obs["frames"])
                    turn_latencies.append(float(stats["latency_ms"]))
                else:
                    assert inproc_engine is not None
                    action, wall_ms = inproc_engine.infer_action(
                        obs["state"], obs["frames"], temperature=args.temperature
                    )
                    stats = {"latency_ms": float(wall_ms)}
                    turn_latencies.append(float(wall_ms))
                parse_ok_count += 1
            except Exception as exc:
                # A failed transport or simulator must be retried, never scored as a failed policy.
                if turn_log and args.backend == "http":
                    if client.last_response_text is None or not isinstance(exc, ValueError):
                        raise
                    raw = client.last_response_text
                if turn_log:
                    turn_log.write(json.dumps({"turn": ti, "state": before, "raw_output": raw,
                                               "error": str(exc), "executed": 0}) + "\n")
                end_reason = f"parse_or_infer_error:{type(exc).__name__}"
                print(f"[LIBERO] {ep_tag} turn {ti}: {exc}", flush=True)
                break

            obs = sim.step(action)
            total_exec += int(obs["executed"])
            if turn_log:
                turn_log.write(json.dumps({
                    "turn": ti, "state": before, "action": action, "raw_output": raw, "stats": stats,
                    "next_state": obs["state"], "executed": obs["executed"], "outcome": obs["outcome"],
                    "done": obs["done"], "success": obs["success"],
                }) + "\n")
            if obs["done"]:
                done = True
                success = bool(obs["success"])
                end_reason = "success" if success else str(obs.get("outcome") or "done")
                break

    return {
        **ep,
        "instruction": instruction,
        "success": success,
        "done": done,
        "end_reason": end_reason,
        "num_turns": len(turn_latencies),
        "parse_ok_turns": parse_ok_count,
        "executed_steps": total_exec,
        "mean_latency_ms": round(float(np.mean(turn_latencies)), 2) if turn_latencies else 0.0,
        "p50_latency_ms": round(float(np.median(turn_latencies)), 2) if turn_latencies else 0.0,
        "turn_latencies_ms": [round(x, 2) for x in turn_latencies],
    }


def _record_episode(args, sim, inproc_engine, compaction, ep):
    directory = (Path(args.artifact_dir).resolve() / ep["suite"] /
                 f"task_{ep['task_id']:02d}" / f"trial_{ep['trial_id']:03d}")
    settings = {
        "model": args.served_name if args.backend == "http" else args.model,
        **{key: getattr(args, key) for key in (
            "backend", "mode", "temperature", "max_turns", "camera_size",
            "prefill_json_header", "compact_window", "compact_stride", "libero_repo",
        )},
        "max_native_steps": MAX_STEP_N_BY_SUITE.get(ep["suite"], 300),
        "video_cameras_left_to_right": list(EpisodeRecorder.CAMERAS),
        "video_view_size": EpisodeRecorder.VIEW_SIZE,
    }
    if directory.exists():
        if not args.resume:
            raise FileExistsError(f"Episode already exists: {directory}")
        record = json.loads((directory / "episode.json").read_text())
        if record["settings"] != settings or not all(
            (directory / name).stat().st_size for name in ("rollout.mp4", "steps.jsonl", "turns.jsonl")
        ):
            raise RuntimeError(f"Cannot resume incomplete or incompatible episode: {directory}")
        return record

    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=f".{directory.name}-") as tmp:
        stage = Path(tmp)
        rec = _evaluate_episode(args, sim, inproc_engine, compaction, ep, stage)
        sim.finish_recording()
        rec["settings"] = settings
        (stage / "episode.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        stage.rename(directory)
    return rec


def evaluate_libero(args: argparse.Namespace) -> dict[str, Any]:
    from spar.inference.suffix_spec import AnchoredCompactionConfig

    shm_dir = Path(args.shm_dir)
    if args.sim_python:
        sim: Any = SubprocessLiberoSim(
            args.sim_python, args.libero_repo, args.mesa_dir, shm_dir, args.camera_size
        )
    else:
        sim = LocalLiberoSim(libero_repo=args.libero_repo, camera_size=args.camera_size)

    inproc_engine = None
    if args.backend == "inproc":
        from spar.edge_5090d.fast_action_engine import Rtx5090DFastActionEngine

        inproc_engine = Rtx5090DFastActionEngine(
            args.model,
            precision=args.precision,
            speculative_method=args.spec_method,
            speculative_tokens=args.spec_tokens,
            periodic_compact_window=args.compact_window,
            periodic_compact_stride=args.compact_stride,
            gpu_memory_utilization=args.gpu_mem,
            max_model_len=args.max_model_len,
            tp=args.tp,
        )

    compaction = (
        AnchoredCompactionConfig(period_m=args.compact_stride, recent_window_w=args.compact_window)
        if args.compact_window > 0
        else None
    )

    suites = (
        ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        if args.suites == "all"
        else [s.strip() for s in args.suites.split(",") if s.strip()]
    )

    episodes: list[dict[str, Any]] = []
    for suite in suites:
        n_tasks = sim.num_tasks(suite)
        if args.task_ids == "all":
            tids = list(range(n_tasks))
        else:
            tids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
        for tid in tids:
            for tr in range(args.trials_per_task):
                episodes.append({"suite": suite, "task_id": tid, "trial_id": tr})

    results: list[dict[str, Any]] = []
    t_wall0 = time.monotonic()

    try:
        for ep_idx, ep in enumerate(episodes):
            if args.artifact_dir:
                rec = _record_episode(args, sim, inproc_engine, compaction, ep)
            else:
                rec = _evaluate_episode(args, sim, inproc_engine, compaction, ep, None)
            results.append(rec)
            print(
                f"[LIBERO] {ep_idx + 1}/{len(episodes)} {ep['suite']}/t{ep['task_id']}/tr{ep['trial_id']} "
                f"success={rec['success']} turns={rec['num_turns']} exec_steps={rec['executed_steps']} "
                f"p50={rec['p50_latency_ms']:.1f}ms reason={rec['end_reason']}",
                flush=True,
            )
    finally:
        sim.close()

    by_suite: dict[str, dict[str, Any]] = {}
    grouped = defaultdict(list)
    all_lats = []
    warm_lats = []
    for r in results:
        grouped[r["suite"]].append(r)
        all_lats.extend(r["turn_latencies_ms"])
        warm_lats.extend(r["turn_latencies_ms"][1:])

    for s, eps in sorted(grouped.items()):
        ns = sum(1 for e in eps if e["success"])
        by_suite[s] = {"success": ns, "total": len(eps), "sr_pct": round(100.0 * ns / max(1, len(eps)), 2)}

    tot_succ = sum(1 for r in results if r["success"])
    summary = {
        "benchmark": "libero",
        "backend": args.backend,
        "mode": args.mode,
        "served_name": args.served_name if args.backend == "http" else args.model,
        "total_episodes": len(results),
        "total_success": tot_succ,
        "overall_sr_pct": round(100.0 * tot_succ / max(1, len(results)), 2),
        "by_suite": by_suite,
        "total_action_turns": len(all_lats),
        "warm_p50_ms": round(float(np.median(warm_lats)), 2) if warm_lats else (round(float(np.median(all_lats)), 2) if all_lats else 0.0),
        "overall_mean_ms": round(float(np.mean(all_lats)), 2) if all_lats else 0.0,
        "wall_clock_s": round(time.monotonic() - t_wall0, 1),
        "episodes": results,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n=== LIBERO CLOSED-LOOP SUMMARY ===\n"
        f"  Overall SR     : {summary['overall_sr_pct']:.2f}% ({tot_succ}/{len(results)})\n"
        f"  By Suite       : {json.dumps(by_suite)}\n"
        f"  Warm P50 / Mean: {summary['warm_p50_ms']:.2f} ms / {summary['overall_mean_ms']:.2f} ms "
        f"({len(all_lats)} turns)\n"
        f"  Wall Clock     : {summary['wall_clock_s']:.1f} s\n",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Closed-loop LIBERO / LIBERO-Plus / LIBERO-Pro evaluator for SPAR.")
    p.add_argument("--worker-mode", choices=["eval", "sim"], default="eval")
    p.add_argument("--backend", choices=["http", "inproc"], default="http")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM base URL.")
    p.add_argument("--served-name", default="spar-9b", help="Served model name for --backend http.")
    p.add_argument("--model", default="", help="Model directory for --backend inproc.")
    p.add_argument("--precision", default="mixed_nvfp4_fp8", help="Precision mode for --backend inproc.")
    p.add_argument("--spec-method", default="suffix")
    p.add_argument("--spec-tokens", type=int, default=24)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--gpu-mem", type=float, default=0.88)
    p.add_argument("--max-model-len", type=int, default=24576)
    p.add_argument("--mode", choices=["fast", "think"], default="fast")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--suites", default="libero_spatial", help="Comma-separated suites or 'all'.")
    p.add_argument("--task-ids", default="0,1", help="Comma-separated task IDs or 'all'.")
    p.add_argument("--trials-per-task", type=int, default=1)
    p.add_argument("--max-turns", type=int, default=35)
    p.add_argument("--camera-size", type=int, default=512)
    p.add_argument("--compact-window", type=int, default=0, help="Anchored vision compaction window W (0=disabled).")
    p.add_argument("--compact-stride", type=int, default=8, help="Anchored vision compaction period M.")
    p.add_argument("--prefill-json-header", action="store_true", default=True)
    p.add_argument("--no-prefill-json-header", dest="prefill_json_header", action="store_false")
    p.add_argument("--uuid-image-cache", action="store_true", default=True)
    p.add_argument("--no-uuid-image-cache", dest="uuid_image_cache", action="store_false")
    p.add_argument("--sim-python", default="", help="Optional separate Python binary with LIBERO installed.")
    p.add_argument("--libero-repo", default="", help="Optional path to LIBERO / LIBERO-Plus / LIBERO-Pro checkout.")
    p.add_argument("--mesa-dir", default="", help="Optional Mesa llvmpipe prefix for headless CPU rendering.")
    p.add_argument("--shm-dir", default="/dev/shm/spar_libero_frames")
    p.add_argument("--out", default="", help="Optional JSON summary output path.")
    p.add_argument("--artifact-dir", default="", help="Record a video, native steps and policy turns for every episode.")
    p.add_argument("--resume", action="store_true", help="Reuse completed episodes from --artifact-dir.")
    args = p.parse_args()

    if args.worker_mode == "sim":
        run_sim_worker(args.libero_repo, Path(args.shm_dir), args.camera_size)
    else:
        evaluate_libero(args)


if __name__ == "__main__":
    main()
