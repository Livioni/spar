# RoboSuite Zero-Shot Evaluation & Integration Guide

`eval_robosuite.py` provides a drop-in closed-loop evaluator for standard single-arm Franka Panda tasks in [RoboSuite](https://github.com/ARISE-Initiative/robosuite) (`1.4.x` and `1.5.x`) using SPAR checkpoints.

Even with **zero standalone RoboSuite demonstrations** in CPT or Co-SFT, aligning the six protocol/physics invariants below yields **100% zero-shot success on `Lift`** and **90%–100% on `Stack`** across both 9B and 27B checkpoints.

---

## Quick Start

Start any OpenAI-compatible vLLM policy server (see [Serving](../serving/README.md)), then run:

```bash
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b \
  TASKS=Lift,Stack TRIALS_PER_TASK=10 SEED_BASE=100 \
  bash examples/eval/eval_robosuite.sh
```

If RoboSuite / MuJoCo lives in a separate Python environment (with optional headless CPU Mesa rendering):

```bash
MODEL_ENDPOINT=http://127.0.0.1:8000/v1 SERVED_NAME=spar-9b \
  SIM_PYTHON=/path/to/robosuite_env/bin/python \
  MESA_DIR=/path/to/mesa \
  TASKS=Lift,Stack TRIALS_PER_TASK=10 \
  bash examples/eval/eval_robosuite.sh
```

---

## Six Critical Integration Pitfalls (Why Custom Wrappers Often Score 0%)

Porting a LIBERO wrapper or writing a naive RoboSuite loop commonly fails at **0%–20%** if any single invariant below is missed. Every failure mode was verified via controlled single-factor ablations on `Lift` (10 episodes, fixed seeds `100..109`):

| # | Pitfall | Mechanism | Single-Factor `Lift` Ablation | Built-In Fix in `eval_robosuite.py` |
| --- | --- | --- | --- | --- |
| **1** | **Negative `z_base` Table-Floor Prior** | In RoboSuite, `robot0_base` is at `z = 0.912 m` while the table is at `z = 0.800 m`, placing tabletop objects at `z_base = -8.2 to -2.2 cm`. In single-arm tabletop training domains (LIBERO/RoboCasa/CALVIN), `z_obs >= -0.2 cm` (`pct(z < -5 cm) = 0.00%`), so policies stop at `z ≈ 0 cm` and close in mid-air ~8 cm above the object. | `0%–20%` → **`100%`** | Lossless observation shift `z_obs += (base_z - workspace_z) * 100.0` (table = `0.0 cm`); relative ΔEEF kinematics remain exact. |
| **2** | **`done` Never Becomes `True` on Success** | Unlike LIBERO, RoboSuite's `MujocoEnv.step()` only sets `done = True` at `timestep >= horizon`. Relying on `if done:` never stops after lifting, causing the policy to continue moving (and drop the object) while scoring `0%`. | **`0%`** (despite `10/10` ever succeeding) | Check `env._check_success()` on every inner substep of `RoboSuiteMotionController.move()` and terminate immediately. |
| **3** | **Camera Orientation & Horizontal Handedness** | Raw OpenGL frames are upside down; vertical-only flip (`[::-1]`) is upright but horizontally mirrored relative to LIBERO's `[::-1, ::-1]` (`+y` points right instead of left in `agentview`). Even rewriting the text prompt does not override first-turn visual-Y priors (`y_sign_match = 0.00`). | Raw: `10%`<br>`[::-1]` + LIBERO prompt: `0%–20%`<br>`[::-1]` + flipped prompt: `50%–60%` (2.6× turns) | Always apply `arr[::-1, ::-1]` to both `agentview_image` and `robot0_eye_in_hand_image` with `ROBOSUITE_ENV_PROMPT`. |
| **4** | **Default 8-DoF `JointVelocityController`** | Calling `robosuite.make("Lift", robots="Panda")` without `controller_configs` defaults to 8-DoF joint velocity control instead of 7-DoF Cartesian `OSC_POSE`. | **`0%`** (`min_dist = 21.3 cm`) | Explicitly pass `OSC_POSE` config (`load_osc_pose_config()`, supporting both 1.4.x and 1.5.x). |
| **5** | **Single-Step `env.step()` Without `MotionController`** | SPAR outputs macro ΔEEF setpoints (several cm/rad per turn) expecting closed-loop convergence to rest; a single OSC step moves ~0.9 cm and `PandaGripper` needs ~8 steps (`GRIP_RATE = 0.25`) to close. | **`0%`** (`max_lift = 0.0 cm`) | Execute every turn with closed-loop `RoboSuiteMotionController` (PD + inertial decoupling). |
| **6** | **Gripper Sign Inversion & `1.5.x` API Changes** | `PandaGripper` uses `-1.0 = OPEN, +1.0 = CLOSE` (opposite of positive width delta), and resets half-closed (`4.17 cm`). In `robosuite 1.5.x`, `robot.controller` moved to `composite_controller.part_controllers["right"]` and `robot0_eef_quat_site` differs from `robot0_eef_quat` by ~90° yaw. | Inverted gripper: `20%`<br>No open-stab: `+87%` turns | Map `dw > 0 → -1`, `dw < 0 → +1`; run 10-step open stabilization after `reset()`; auto-detect 1.4/1.5 controller and always read `robot0_eef_quat`. |

---

## Zero-Shot Reference Results (`eval_robosuite.py`, Seeds `100..109`)

Evaluated zero-shot with `camera_size=512`, `max_turns=30`, `temperature=0.2`, default `align_z_table=True`:

| Checkpoint | `Lift` (Unshifted `z_base`) | `Lift` (Aligned `eval_robosuite.py`) | `Stack` (Aligned `eval_robosuite.py`) |
| --- | ---: | ---: | ---: |
| **SPAR-9B (Co-SFT)** | `0/10` (0%) | **`10/10` (100%)** *(6.7 turns)* | **`9/10` (90%)** *(18.5 turns)* |
| **SPAR-9B (LIBERO RL)** | `1/10` (10%) | **`10/10` (100%)** *(6.6 turns)* | **`9/10` (90%)** *(16.5 turns)* |
| **SPAR-9B (Universal)** | `2/10` (20%) | **`10/10` (100%)** *(6.3 turns)* | **`9/10` (90%)** *(17.4 turns)* |
| **SPAR-27B (Co-SFT)** | `0/8` (0%) | **`10/10` (100%)** *(9.2 turns)* | **`10/10` (100%)** *(13.7 turns)* |

*Note on zero-shot harder tasks (`PickPlaceCan`, `NutAssemblySquare`, `Door`):* Policies execute valid grasps, lifts, and handle rotations under this wrapper without protocol errors, but remain 0% zero-shot due to workspace range (`PickPlaceCan` target compartment at `y_base = +50.2 cm` outside tabletop training bounds), millimeter peg-hole insertion priors (`NutAssemblySquare`), and simultaneous latch-press-and-pull dynamics (`Door`).
