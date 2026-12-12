"""Unit tests for the closed-loop RoboSuite evaluator invariants (no MuJoCo install required)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

EVAL_PATH = Path(__file__).resolve().parents[1] / "examples" / "eval" / "eval_robosuite.py"
_SPEC = importlib.util.spec_from_file_location("spar_eval_robosuite", EVAL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MOD)


def _mock_scene(base_z: float = 0.912, table_z: float | None = 0.800, bin1_z: float | None = None, v15: bool = False):
    model = SimpleNamespace(body_name2id=lambda name: 0)
    data = SimpleNamespace(body_xpos=np.array([[0.0, 0.0, base_z]]), body_xmat=np.eye(3).reshape(1, 9))
    ctrl = SimpleNamespace(eef_name="gripper0_grip_site", uncoupling=False)
    grip = SimpleNamespace(current_action=np.array([-1.0]))
    if v15:
        robot = SimpleNamespace(
            controller=None,
            composite_controller=SimpleNamespace(part_controllers={"right": ctrl}),
            gripper={"right": grip},
        )
    else:
        robot = SimpleNamespace(controller=ctrl, gripper=grip)
    return SimpleNamespace(
        sim=SimpleNamespace(model=model, data=data),
        robots=[robot],
        table_offset=np.array([0.0, 0.0, table_z]) if table_z is not None else None,
        bin1_pos=np.array([0.0, 0.0, bin1_z]) if bin1_z is not None else None,
    )


def test_workspace_z_shift_table_and_bin():
    sc_table = _mock_scene(base_z=0.912, table_z=0.800)
    assert np.isclose(MOD.workspace_z_shift_cm(sc_table), 11.2, atol=1e-6)

    sc_bin = _mock_scene(base_z=0.912, table_z=None, bin1_z=0.820)
    assert np.isclose(MOD.workspace_z_shift_cm(sc_bin), 9.2, atol=1e-6)


def test_orient_robosuite_image_rot180():
    img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    out = MOD.orient_robosuite_image(img)
    assert out.flags["C_CONTIGUOUS"]
    assert np.array_equal(out[0, 0], img[-1, -1])
    assert np.array_equal(out[-1, -1], img[0, 0])


def test_robosuite_14_and_15_controller_and_gripper_lookup():
    sc14 = _mock_scene(v15=False)
    sc15 = _mock_scene(v15=True)
    assert MOD.get_arm_controller(sc14).eef_name == "gripper0_grip_site"
    assert MOD.get_arm_controller(sc15).eef_name == "gripper0_grip_site"
    assert MOD.get_gripper(sc14).current_action[0] == -1.0
    assert MOD.get_gripper(sc15).current_action[0] == -1.0


def test_cli_defaults_enable_all_p0_fixes():
    args = MOD.build_arg_parser().parse_args([])
    assert args.align_z_table is True
    assert args.camera_size == 512
    assert args.tasks == "Lift,Stack"
    assert args.mode == "fast"
    assert MOD.RoboSuiteMotionController.SCHEMA == {
        "arm": ("x", "y", "z", "roll", "pitch", "yaw"),
        "gripper": ("width",),
    }
