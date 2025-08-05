"""SO-101 kinematics and smooth trajectory helpers for LeKiwi."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from kinpy import build_serial_chain_from_mjcf
from scipy.optimize import least_squares

import pylekiwi

_MODEL_FILE = os.path.join(
    os.path.dirname(pylekiwi.__file__), "data/SO101/lekiwi_so101_new_calib.xml"
)

# Joint limits from lekiwi_so101_new_calib.xml (radians)
JOINT_LIMITS = np.array(
    [
        [-1.919, 1.919],   # shoulder_pan
        [-1.745, 1.745],   # shoulder_lift
        [-1.690, 1.690],   # elbow_flex
        [-1.658, 1.658],   # wrist_flex
        [-2.743, 2.841],   # wrist_roll
    ],
    dtype=float,
)

GRIPPER_CLOSED = -0.10
GRIPPER_OPEN = 0.85


@lru_cache(maxsize=1)
def get_chain():
    with open(_MODEL_FILE, "rb") as f:
        return build_serial_chain_from_mjcf(
            f.read(), "moving_jaw_so101_v1", model_dir=os.path.dirname(_MODEL_FILE)
        )


def gripper_fk(joint_angles: tuple[float, ...] | np.ndarray, gripper_pos: float = 0.5):
    chain = get_chain()
    names = chain.get_joint_parameter_names()
    tfs = chain.forward_kinematics(
        dict(zip(names, [*joint_angles, gripper_pos])), end_only=False
    )
    return tfs["gripper"]


def solve_topdown_ik(
    target_xyz: tuple[float, float, float] | np.ndarray,
    *,
    pitch_rad: float = np.pi / 2,
    wrist_roll: float = 0.0,
    q_init: tuple[float, ...] | np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    """Solve 5-DOF IK for the `gripper` frame at target_xyz with desired pitch.

    pitch_rad = pi/2 points the gripper straight down (-z_gripper = [0, 0, -1]).
    """
    target_xyz = np.asarray(target_xyz, dtype=float)
    pan0 = float(-np.arctan2(target_xyz[1], max(0.05, target_xyz[0] - 0.0388)))

    if q_init is None:
        sl0, ef0 = 0.6, 0.2
    else:
        pan0 = float(q_init[0])
        sl0, ef0 = float(q_init[1]), float(q_init[2])

    def residual(x):
        pan, sl, ef = x
        wf = pitch_rad - sl - ef
        tf = gripper_fk([pan, sl, ef, wf, wrist_roll])
        pos_err = tf.pos - target_xyz
        # Soft penalty if wf nears joint limits
        wf_pen = max(0.0, abs(wf) - 1.60) * 10.0
        return np.array([pos_err[0], pos_err[1], pos_err[2], wf_pen])

    res = least_squares(
        residual,
        x0=[pan0, sl0, ef0],
        bounds=(
            [JOINT_LIMITS[0, 0], JOINT_LIMITS[1, 0], JOINT_LIMITS[2, 0]],
            [JOINT_LIMITS[0, 1], JOINT_LIMITS[1, 1], JOINT_LIMITS[2, 1]],
        ),
        ftol=1e-6,
        xtol=1e-6,
    )
    pan, sl, ef = float(res.x[0]), float(res.x[1]), float(res.x[2])
    wf = float(pitch_rad - sl - ef)
    q = (pan, sl, ef, wf, float(wrist_roll))
    tf = gripper_fk(q)
    err = float(np.linalg.norm(tf.pos - target_xyz))
    if err > 0.005 or abs(wf) > 1.65:
        raise ValueError(
            f"Top-down IK failed for {target_xyz}: pos_err={err:.4f}m, wf={wf:.3f}"
        )
    return q
