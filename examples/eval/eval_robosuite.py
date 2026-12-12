#!/usr/bin/env python3
"""Closed-loop RoboSuite (1.4.x / 1.5.x) evaluation client for SPAR.

Implements all six protocol alignment invariants required for zero-shot SPAR
execution on standard single-arm Franka Panda RoboSuite tasks (e.g. ``Lift``,
``Stack``, ``Door``, ``PickPlaceCan``, ``NutAssemblySquare``):

  1. Explicit 7-DoF ``OSC_POSE`` controller (never the default 8-DoF joint velocity controller).
  2. Closed-loop ``RoboSuiteMotionController`` with PD + inertial decoupling until rest.
  3. Immediate per-substep ``env._check_success()`` early termination (RoboSuite's
     ``MujocoEnv.step()`` never sets ``done=True`` on success before ``horizon``).
  4. Lossless workspace Z-table alignment (``z_obs = z_base + (base_z - workspace_z) * 100``
     so the table sits at ``z = 0.0 cm`` while relative delta-EEF kinematics stay exact).
  5. 180-degree image rotation (``[::-1, ::-1]``) on both ``agentview_image`` and
     ``robot0_eye_in_hand_image`` matching SPAR's LIBERO visual-Y handedness convention.
  6. 10-step initial gripper-open stabilization (``-1.0 = OPEN``, ``+1.0 = CLOSE``).

Supports:
  - ``--backend http``   : OpenAI-compatible vLLM endpoint (e.g. ``serve_5090d.sh``)
  - ``--backend inproc`` : Direct in-process ``vllm.LLM`` execution (RTX 5090D engine)
  - ``--sim-python``     : Optional isolated Python environment with ``robosuite`` / MuJoCo
                           installed + optional ``--mesa-dir`` for headless CPU rendering.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. RoboSuite 1.4.x / 1.5.x Compatibility Helpers & MotionController
# ---------------------------------------------------------------------------
DEFAULT_TASK_INSTRUCTIONS: dict[str, str] = {
    "Lift": "pick up the red cube",
    "Stack": "pick up the red cube and stack it on top of the green cube",
    "Door": "push down the wooden door handle and pull the door open",
    "PickPlaceCan": "pick up the red soda can and place it in the front-left compartment of the dark bin on the left",
    "NutAssemblySquare": "pick up the brown square nut by its handle and place it onto the brown square peg",
}

ROBOSUITE_ENV_PROMPT = (
    "- agentview: a fixed camera; the robot's base is at the top of its image, "
    "+x points toward the bottom of the image and +y toward its left.\n"
    "- wrist: a camera on the gripper; with the gripper pointing straight down at yaw 0, "
    "+x points toward the top of its image and +y toward its right.\n"
    "- the episode ends by itself as soon as the task is done: while observations keep coming, "
    "the task is not done yet."
)


def get_arm_controller(scene: Any) -> Any:
    """Return the active single-arm OSC controller across robosuite 1.4.x and 1.5.x."""
    robot = scene.robots[0]
    ctrl = getattr(robot, "controller", None)
    if ctrl is not None:
        return ctrl
    composite = getattr(robot, "composite_controller", None)
    if composite is not None:
        parts = getattr(composite, "part_controllers", None) or {}
        if "right" in parts:
            return parts["right"]
        if parts:
            return next(iter(parts.values()))
    return None


def get_gripper(scene: Any) -> Any:
    """Return the active gripper object across robosuite 1.4.x and 1.5.x."""
    grip = scene.robots[0].gripper
    if isinstance(grip, dict):
        return grip.get("right") or next(iter(grip.values()))
    return grip


def load_osc_pose_config() -> dict[str, Any]:
    """Load the 7-DoF Panda OSC_POSE controller config for robosuite 1.4.x or 1.5.x."""
    try:
        from robosuite.controllers import load_controller_config

        return load_controller_config(default_controller="OSC_POSE")
    except ImportError:
        from robosuite.controllers import load_composite_controller_config

        return load_composite_controller_config(controller="BASIC", robot="Panda")


def workspace_z_shift_cm(scene: Any) -> float:
    """Compute constant Z offset (cm) that places the RoboSuite workspace surface at z = 0.0 cm.

    In standard RoboSuite Panda tasks, ``robot0_base`` sits at ``z ≈ 0.912 m`` while the
    table/bin sits at ``z ≈ 0.800 m``, yielding negative base-frame heights (``z ≈ -8 cm``).
    Shifting reported ``state['arm']['z']`` by ``+(base_z - workspace_z) * 100.0`` aligns
    observations with tabletop single-arm training priors while keeping relative ΔEEF
    kinematics 100% invariant.
    """
    sim = scene.sim
    body = sim.model.body_name2id("robot0_base")
    base_z = float(sim.data.body_xpos[body][2])
    table_offset = getattr(scene, "table_offset", None)
    bin1_pos = getattr(scene, "bin1_pos", None)
    if table_offset is not None:
        ws_z = float(table_offset[2])
    elif bin1_pos is not None:
        ws_z = float(bin1_pos[2])
    else:
        ws_z = 0.80
    return (base_z - ws_z) * 100.0


def orient_robosuite_image(arr: np.ndarray) -> np.ndarray:
    """Rotate raw OpenGL RoboSuite camera image by 180 deg (``[::-1, ::-1]``) for LIBERO-aligned +y."""
    return np.ascontiguousarray(arr[::-1, ::-1], dtype=np.uint8)


class RoboSuiteMotionController:
    """Executes one SPAR relative setpoint action on RoboSuite's Franka Panda via closed-loop OSC PD."""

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
        self.gripper = get_gripper(scene)

        # Targets are computed in raw base frame; constant Z offset cancels for relative deltas.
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

    def move(self, budget: int) -> tuple[dict[str, np.ndarray], list[list[float]], list[float], bool, bool, str]:
        """Run closed-loop OSC control until rest, budget exhaustion, or immediate task success."""
        actions: list[list[float]] = []
        rewards: list[float] = []
        for _ in range(min(self.MAX_ACTION_STEP_N, budget)):
            native_action = np.concatenate([self._arm_offsets(), [self._grip_direction()]])
            self.observation, reward, done, _ = self.scene.step(native_action)
            actions.append(native_action.tolist())
            rewards.append(float(reward))
            if bool(self.scene._check_success()):
                return self.observation, actions, rewards, True, True, "done"
            if done:
                return self.observation, actions, rewards, True, False, "done"
            outcome = self._step_outcome()
            if outcome is not None:
                return self.observation, actions, rewards, False, False, outcome
        done = len(actions) >= budget
        return self.observation, actions, rewards, done, False, ("budget" if done else "timeout")

    @classmethod
    def state(
        cls, scene: Any, observation: dict[str, np.ndarray], *, align_z_table: bool = True
    ) -> dict[str, dict[str, float]]:
        values = cls._measured_quantities(scene, observation)
        if align_z_table:
            values["z"] += workspace_z_shift_cm(scene)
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

        ctrl = get_arm_controller(self.scene)
        if ctrl is None or not getattr(ctrl, "uncoupling", False):
            return offsets
        if not all(hasattr(ctrl, attr) for attr in ("mass_matrix", "J_full", "J_pos", "J_ori", "kd", "kp")):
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
        # PandaGripper convention: -1.0 = OPEN, +1.0 = CLOSE.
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
        ctrl = get_arm_controller(self.scene)
        site = getattr(ctrl, "eef_name", None) or getattr(self.gripper, "important_sites", {}).get("grip_site", "gripper0_grip_site")
        return (
            np.array(sim.data.get_site_xvelp(site), dtype=np.float64),
            np.array(sim.data.get_site_xvelr(site), dtype=np.float64),
        )

    def _opening(self) -> float:
        cur = getattr(self.gripper, "current_action", None)
        if cur is None:
            return 0.0
        return float(cur[0])

    @staticmethod
    def _tool(observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        # Always read robot0_eef_quat (NOT robosuite 1.5's 90-deg yaw-rotated robot0_eef_quat_site).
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


# ---------------------------------------------------------------------------
# 2. Local / Subprocess RoboSuite Simulator Engine
# ---------------------------------------------------------------------------
class LocalRoboSuiteSim:
    """In-process MuJoCo + RoboSuite simulator wrapper."""

    OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
    STABILIZATION_STEP_N = 10

    def __init__(self, camera_size: int = 512, max_sim_steps: int = 400, align_z_table: bool = True) -> None:
        import mujoco  # noqa: F401
        import robosuite

        self._robosuite = robosuite
        self.camera_size = int(camera_size)
        self.max_sim_steps = int(max_sim_steps)
        self.align_z_table = bool(align_z_table)
        self.scene: Any = None
        self.observation: dict[str, Any] | None = None
        self.executed_total = 0
        self._render_cache: dict[tuple[int, int, bool], Any] = {}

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

    def open_episode(self, task: str, seed: int, instruction: str = "") -> dict[str, Any]:
        if self.scene is not None:
            self.scene.close()
            self.scene = None

        np.random.seed(seed)
        self.scene = self._robosuite.make(
            env_name=task,
            robots="Panda",
            controller_configs=load_osc_pose_config(),
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=self.camera_size,
            camera_widths=self.camera_size,
            horizon=self.max_sim_steps + self.STABILIZATION_STEP_N + 50,
        )
        np.random.seed(seed)
        self.scene.reset()

        # 10-step open-gripper stabilization (eliminates half-closed ~4.17 cm Panda reset).
        stab = np.zeros(self.scene.action_dim, dtype=np.float64)
        stab[-1] = -1.0
        with self._no_render(self.scene):
            for _ in range(self.STABILIZATION_STEP_N - 1):
                self.scene.step(stab)
        self.observation, _, _, _ = self.scene.step(stab)
        self.executed_total = 0

        instr = instruction.strip() or DEFAULT_TASK_INSTRUCTIONS.get(task, f"complete the {task} task")
        return {
            "state": RoboSuiteMotionController.state(self.scene, self.observation, align_z_table=self.align_z_table),
            "frames": self._extract_frames(self.observation),
            "instruction": instr,
            "done": False,
            "success": False,
            "executed": 0,
            "outcome": None,
        }

    def step(self, action: dict[str, dict[str, float]]) -> dict[str, Any]:
        rem_budget = self.max_sim_steps - self.executed_total
        if rem_budget <= 0:
            return {
                "state": RoboSuiteMotionController.state(self.scene, self.observation, align_z_table=self.align_z_table),
                "frames": None,
                "done": True,
                "success": False,
                "executed": 0,
                "outcome": "budget",
            }
        with self._no_render(self.scene):
            self.observation, actions, _rewards, done, success, outcome = RoboSuiteMotionController(
                self.scene, self.observation, action
            ).move(rem_budget)
        self.executed_total += len(actions)
        if self.executed_total >= self.max_sim_steps:
            done = True
        frames = None
        if not done:
            if len(actions) > 0:
                self.observation = self.scene._get_observations(force_update=True)
            frames = self._extract_frames(self.observation)
        else:
            self.scene.close()
            self.scene = None
        return {
            "state": (
                RoboSuiteMotionController.state(self.scene, self.observation, align_z_table=self.align_z_table)
                if self.scene is not None
                else None
            ),
            "frames": frames,
            "done": bool(done),
            "success": bool(success),
            "executed": len(actions),
            "outcome": outcome,
        }

    def close(self) -> None:
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def _extract_frames(self, obs: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
        im0 = orient_robosuite_image(obs[self.OBS_KEYS[0]])
        im1 = orient_robosuite_image(obs[self.OBS_KEYS[1]])
        return [("agentview", im0), ("wrist", im1)]


def run_sim_worker(shm_dir: Path, camera_size: int, max_sim_steps: int, align_z_table: bool) -> None:
    """Isolated JSON-RPC simulator worker (for cross-Python RoboSuite execution)."""
    proto_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("EGL_PLATFORM", "device")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    os.environ.setdefault("XDG_RUNTIME_DIR", tempfile.mkdtemp(prefix="spar_rs_xdg_"))

    sim = LocalRoboSuiteSim(camera_size=camera_size, max_sim_steps=max_sim_steps, align_z_table=align_z_table)
    shm_dir.mkdir(parents=True, exist_ok=True)
    f0 = shm_dir / f"robosuite_sim_{os.getpid()}_cam0.npy"
    f1 = shm_dir / f"robosuite_sim_{os.getpid()}_cam1.npy"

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
        elif cmd == "open":
            resp = sim.open_episode(req["task"], int(req["seed"]), req.get("instruction", ""))
            proto_out.write(json.dumps(serialize(resp)) + "\n")
            proto_out.flush()
        elif cmd == "step":
            resp = sim.step(req["action"])
            proto_out.write(json.dumps(serialize(resp)) + "\n")
            proto_out.flush()


class SubprocessRoboSuiteSim:
    """Client proxy talking to ``--worker-mode sim`` in an isolated Python/Mesa environment."""

    def __init__(
        self, sim_python: str, mesa_dir: str, shm_dir: Path, camera_size: int, max_sim_steps: int, align_z_table: bool
    ) -> None:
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
            "--shm-dir",
            str(shm_dir),
            "--camera-size",
            str(camera_size),
            "--max-sim-steps",
            str(max_sim_steps),
        ]
        if not align_z_table:
            cmd.append("--no-align-z-table")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        ready = self.proc.stdout.readline()  # type: ignore[union-attr]
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError(f"RoboSuite sim worker failed to initialize: {ready!r}")

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        out = self.proc.stdout.readline()
        if not out:
            raise RuntimeError("RoboSuite sim worker terminated unexpectedly")
        return json.loads(out)

    def open_episode(self, task: str, seed: int, instruction: str = "") -> dict[str, Any]:
        resp = self._call({"cmd": "open", "task": task, "seed": seed, "instruction": instruction})
        return self._hydrate(resp)

    def step(self, action: dict[str, dict[str, float]]) -> dict[str, Any]:
        resp = self._call({"cmd": "step", "action": action})
        return self._hydrate(resp)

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
def evaluate_robosuite(args: argparse.Namespace) -> dict[str, Any]:
    from spar.inference.edge_engine import OpenAIVLLMActionClient, format_robot_system_prompt
    from spar.inference.suffix_spec import AnchoredCompactionConfig

    shm_dir = Path(args.shm_dir)
    if args.sim_python:
        sim: Any = SubprocessRoboSuiteSim(
            args.sim_python, args.mesa_dir, shm_dir, args.camera_size, args.max_sim_steps, args.align_z_table
        )
    else:
        sim = LocalRoboSuiteSim(
            camera_size=args.camera_size, max_sim_steps=args.max_sim_steps, align_z_table=args.align_z_table
        )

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

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    episodes = [
        {"task": task, "trial_id": tr, "seed": args.seed_base + tr}
        for task in tasks
        for tr in range(args.trials_per_task)
    ]

    results: list[dict[str, Any]] = []
    t_wall0 = time.monotonic()

    try:
        for ep_idx, ep in enumerate(episodes):
            obs = sim.open_episode(ep["task"], ep["seed"], args.instruction)
            ep_tag = f"{ep['task']}_s{ep['seed']}_{ep_idx}"

            if args.backend == "http":
                client = OpenAIVLLMActionClient(
                    base_url=args.base_url,
                    model_name=args.served_name,
                    environment_prompt=ROBOSUITE_ENV_PROMPT,
                    instruction=obs["instruction"],
                    schema=RoboSuiteMotionController.SCHEMA,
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
                sys_prompt = format_robot_system_prompt(ROBOSUITE_ENV_PROMPT, obs["instruction"])
                inproc_engine.reset_episode(sys_prompt, schema=RoboSuiteMotionController.SCHEMA, episode_id=ep_tag)

            turn_latencies: list[float] = []
            parse_ok_count = 0
            total_exec = 0
            success = False
            done = False
            end_reason = "max_turns"

            for ti in range(args.max_turns):
                try:
                    if args.backend == "http":
                        action, _raw, stats = client.step(obs["state"], obs["frames"])
                        turn_latencies.append(float(stats["latency_ms"]))
                    else:
                        assert inproc_engine is not None
                        action, wall_ms = inproc_engine.infer_action(
                            obs["state"], obs["frames"], temperature=args.temperature
                        )
                        turn_latencies.append(float(wall_ms))
                    parse_ok_count += 1
                except Exception as exc:
                    end_reason = f"parse_or_infer_error:{type(exc).__name__}"
                    print(f"[ROBOSUITE] {ep_tag} turn {ti}: {exc}", flush=True)
                    break

                obs = sim.step(action)
                total_exec += int(obs["executed"])
                if obs["done"]:
                    done = True
                    success = bool(obs["success"])
                    end_reason = "success" if success else str(obs.get("outcome") or "done")
                    break

            rec = {
                **ep,
                "instruction": obs.get("instruction", ""),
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
            results.append(rec)
            print(
                f"[ROBOSUITE] {ep_idx + 1}/{len(episodes)} {ep['task']}/seed{ep['seed']} "
                f"success={success} turns={rec['num_turns']} exec_steps={total_exec} "
                f"p50={rec['p50_latency_ms']:.1f}ms reason={end_reason}",
                flush=True,
            )
    finally:
        sim.close()

    by_task: dict[str, dict[str, Any]] = {}
    grouped = defaultdict(list)
    all_lats: list[float] = []
    warm_lats: list[float] = []
    for r in results:
        grouped[r["task"]].append(r)
        all_lats.extend(r["turn_latencies_ms"])
        warm_lats.extend(r["turn_latencies_ms"][1:])

    for t, eps in sorted(grouped.items()):
        ns = sum(1 for e in eps if e["success"])
        by_task[t] = {"success": ns, "total": len(eps), "sr_pct": round(100.0 * ns / max(1, len(eps)), 2)}

    tot_succ = sum(1 for r in results if r["success"])
    summary = {
        "benchmark": "robosuite",
        "backend": args.backend,
        "mode": args.mode,
        "align_z_table": args.align_z_table,
        "served_name": args.served_name if args.backend == "http" else args.model,
        "total_episodes": len(results),
        "total_success": tot_succ,
        "overall_sr_pct": round(100.0 * tot_succ / max(1, len(results)), 2),
        "by_task": by_task,
        "total_action_turns": len(all_lats),
        "warm_p50_ms": (
            round(float(np.median(warm_lats)), 2)
            if warm_lats
            else (round(float(np.median(all_lats)), 2) if all_lats else 0.0)
        ),
        "overall_mean_ms": round(float(np.mean(all_lats)), 2) if all_lats else 0.0,
        "wall_clock_s": round(time.monotonic() - t_wall0, 1),
        "episodes": results,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n=== ROBOSUITE CLOSED-LOOP SUMMARY ===\n"
        f"  Overall SR     : {summary['overall_sr_pct']:.2f}% ({tot_succ}/{len(results)})\n"
        f"  By Task        : {json.dumps(by_task)}\n"
        f"  Warm P50 / Mean: {summary['warm_p50_ms']:.2f} ms / {summary['overall_mean_ms']:.2f} ms "
        f"({len(all_lats)} turns)\n"
        f"  Wall Clock     : {summary['wall_clock_s']:.1f} s\n",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Closed-loop RoboSuite (1.4.x / 1.5.x) evaluator for SPAR.")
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
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--tasks", default="Lift,Stack", help="Comma-separated RoboSuite task names.")
    p.add_argument("--instruction", default="", help="Optional custom task instruction override.")
    p.add_argument("--trials-per-task", type=int, default=10)
    p.add_argument("--seed-base", type=int, default=100)
    p.add_argument("--max-turns", type=int, default=30)
    p.add_argument("--max-sim-steps", type=int, default=400)
    p.add_argument("--camera-size", type=int, default=512)
    p.add_argument("--align-z-table", action="store_true", default=True, help="Shift observed Z so workspace surface is 0.0 cm.")
    p.add_argument("--no-align-z-table", dest="align_z_table", action="store_false")
    p.add_argument("--compact-window", type=int, default=0, help="Anchored vision compaction window W (0=disabled).")
    p.add_argument("--compact-stride", type=int, default=8, help="Anchored vision compaction period M.")
    p.add_argument("--prefill-json-header", action="store_true", default=True)
    p.add_argument("--no-prefill-json-header", dest="prefill_json_header", action="store_false")
    p.add_argument("--uuid-image-cache", action="store_true", default=True)
    p.add_argument("--no-uuid-image-cache", dest="uuid_image_cache", action="store_false")
    p.add_argument("--sim-python", default="", help="Optional separate Python binary with robosuite installed.")
    p.add_argument("--mesa-dir", default="", help="Optional Mesa llvmpipe prefix for headless CPU rendering.")
    p.add_argument("--shm-dir", default="/dev/shm/spar_robosuite_frames")
    p.add_argument("--out", default="", help="Optional JSON summary output path.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker_mode == "sim":
        run_sim_worker(Path(args.shm_dir), args.camera_size, args.max_sim_steps, args.align_z_table)
    else:
        evaluate_robosuite(args)


if __name__ == "__main__":
    main()
