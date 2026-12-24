"""Real-time Rerun debugger for LeKiwi cameras, joint states, and 3D arm pose."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import rerun as rr

from lekiwiclaw.kinematics import get_chain
from lekiwiclaw.perception import Detection

_LINK_ORDER = (
    "shoulder",
    "upper_arm",
    "lower_arm",
    "wrist",
    "gripper",
    "moving_jaw_so101_v1",
)
_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)


class RerunDebugger:
    """Logs LeKiwi cameras, joint/base telemetry, detections, and 3D FK pose to Rerun."""

    def __init__(
        self,
        *,
        app_id: str = "lekiwiclaw",
        spawn: bool = True,
        save_path: str | None = None,
        floor_z: float = -0.105,
    ):
        bin_dir = str(Path(sys.executable).parent)
        if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        rr.init(app_id, spawn=spawn)
        if save_path is not None:
            if spawn:
                rr.set_sinks(rr.GrpcSink(), rr.FileSink(save_path))
            else:
                rr.save(save_path)
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        # Draw a subtle 1x1 m floor outline at floor_z for 3D height reference
        fz = float(floor_z)
        floor_rect = [
            [-0.2, -0.5, fz],
            [0.8, -0.5, fz],
            [0.8, 0.5, fz],
            [-0.2, 0.5, fz],
            [-0.2, -0.5, fz],
        ]
        rr.log(
            "world/floor",
            rr.LineStrips3D([floor_rect], colors=[[160, 160, 160]], radii=[0.002]),
            static=True,
        )

    @staticmethod
    def _tick() -> None:
        rr.set_time("wall_time", timestamp=time.time())

    def log_arm_state(
        self,
        joint_angles: Sequence[float],
        gripper_position: float | None,
        *,
        target_angles: Sequence[float] | None = None,
    ) -> None:
        self._tick()
        for name, val in zip(_JOINT_NAMES, joint_angles):
            rr.log(f"arm/joints/{name}", rr.Scalars(float(val)))
        if gripper_position is not None:
            rr.log("arm/gripper", rr.Scalars(float(gripper_position)))
        if target_angles is not None:
            for name, val in zip(_JOINT_NAMES, target_angles):
                rr.log(f"arm/target/{name}", rr.Scalars(float(val)))

        chain = get_chain()
        names = chain.get_joint_parameter_names()
        g = float(gripper_position) if gripper_position is not None else 0.0
        tfs = chain.forward_kinematics(
            dict(zip(names, [*joint_angles, g])), end_only=False
        )
        pts = [[0.0, 0.0, 0.0]]
        for link_name in _LINK_ORDER:
            if link_name in tfs:
                pts.append([float(v) for v in tfs[link_name].pos])
        rr.log(
            "world/robot/links",
            rr.LineStrips3D([pts], colors=[[255, 140, 40]], radii=[0.008]),
        )
        rr.log(
            "world/robot/joints",
            rr.Points3D(pts, colors=[[255, 200, 120]], radii=[0.011]),
        )
        if "gripper" in tfs:
            g_tf = tfs["gripper"]
            g_pos = np.asarray(g_tf.pos, dtype=float)
            # Gripper tool axis points along -z of the gripper link frame
            g_axis = -np.asarray(g_tf.matrix()[:3, 2], dtype=float) * 0.095
            rr.log(
                "world/robot/gripper_axis",
                rr.Arrows3D(
                    origins=[g_pos.tolist()],
                    vectors=[g_axis.tolist()],
                    colors=[[0, 220, 120]],
                ),
            )

    def log_cameras(
        self,
        base_bgr: np.ndarray | None,
        arm_bgr: np.ndarray | None,
    ) -> None:
        self._tick()
        if base_bgr is not None:
            rr.log("camera/base/image", rr.Image(base_bgr[..., ::-1]))
        if arm_bgr is not None:
            rr.log("camera/arm/image", rr.Image(arm_bgr[..., ::-1]))

    def log_detection(
        self,
        camera: str,
        label: str,
        det: Detection,
        *,
        ground_xy: tuple[float, float] | None = None,
        floor_z: float = -0.105,
    ) -> None:
        self._tick()
        x, y, w, h = det.bbox
        rr.log(
            f"camera/{camera}/detections/{label}",
            rr.Boxes2D(
                mins=[[x, y]],
                sizes=[[w, h]],
                labels=[label],
            ),
        )
        if ground_xy is not None:
            is_container = any(
                k in label.lower() for k in ("box", "container", "cup", "bin")
            )
            color = [220, 170, 80] if is_container else [80, 220, 255]
            rr.log(
                f"world/targets/{label}",
                rr.Points3D(
                    [[ground_xy[0], ground_xy[1], floor_z]],
                    colors=[color],
                    radii=[0.025],
                    labels=[label],
                ),
            )

    def log_base_cmd(self, x_vel: float, y_vel: float, theta_deg_vel: float) -> None:
        self._tick()
        rr.log("base/cmd/x_vel", rr.Scalars(float(x_vel)))
        rr.log("base/cmd/y_vel", rr.Scalars(float(y_vel)))
        rr.log("base/cmd/theta_deg_vel", rr.Scalars(float(theta_deg_vel)))
