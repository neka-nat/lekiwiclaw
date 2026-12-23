"""Safe LeKiwi client wrapper with smooth motion and park-on-exit."""

from __future__ import annotations

import signal
import time
from typing import Sequence

import numpy as np

from pylekiwi.models import (
    ArmCalibrationRequest,
    ArmCalibrationResponse,
    ArmJointCommand,
    ArmState,
    BaseCommand,
    RobotStateRequest,
    RobotStateResponse,
)
from pylekiwi.nodes import ClientControllerWithCameraNode
from pylekiwi.settings import Settings, constants

from lekiwiclaw.kinematics import GRIPPER_OPEN, solve_topdown_ik

# Tucked pose that keeps the arm clear of the base camera's field of view.
TUCK_Q: tuple[float, float, float, float, float] = (-0.17, -1.29, 1.06, 1.24, 0.05)


class SafeLeKiwiClient:
    """Safe wrapper around ClientControllerWithCameraNode."""

    def __init__(
        self,
        host: str = "192.168.3.73",
        port: int = 7447,
        *,
        debugger=None,
    ):
        self.debugger = debugger
        self.settings = Settings(
            zenoh_mode="client",
            zenoh_connect_endpoints=[f"tcp/{host}:{port}"],
            zenoh_enable_multicast=False,
            view_camera=False,
        )
        self.node = ClientControllerWithCameraNode(self.settings)
        self.park_q: tuple[float, float, float, float, float] | None = None
        self.park_gripper: float = 0.5
        self._aborted = False
        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

    def _on_signal(self, signum, frame):
        self._aborted = True
        raise KeyboardInterrupt(f"Received signal {signum}")

    def get_state(self) -> RobotStateResponse:
        replies = self.node.session.get(
            constants.ROBOT_STATE_KEY,
            payload=RobotStateRequest().model_dump_json(),
            timeout=3.0,
        )
        for reply in replies:
            if reply.ok:
                return RobotStateResponse.model_validate_json(
                    reply.ok.payload.to_string()
                )
        raise RuntimeError("No robot state response from LeKiwi host.")

    def get_arm_state(self) -> ArmState:
        state = self.get_state()
        if not state.ok or state.arm_state is None:
            raise RuntimeError(f"Failed to read arm state: {state}")
        return state.arm_state

    def ensure_torque_on(self) -> ArmState:
        """Enable arm torque via maintenance query if currently disabled."""
        arm = self.get_arm_state()
        if arm.torque_enabled:
            return arm
        replies = self.node.session.get(
            constants.ARM_CALIBRATION_KEY,
            payload=ArmCalibrationRequest(action="torque_on").model_dump_json(),
            timeout=3.0,
        )
        for reply in replies:
            if reply.ok:
                resp = ArmCalibrationResponse.model_validate_json(
                    reply.ok.payload.to_string()
                )
                if not resp.ok:
                    raise RuntimeError(f"Failed to enable arm torque: {resp.message}")
                return self.get_arm_state()
        raise RuntimeError("No response from host when enabling arm torque.")

    def tuck(self, gripper_pos: float | None = None, *, max_speed: float = 0.40) -> ArmState:
        """Move smoothly to TUCK_Q so the base camera has an unobstructed view."""
        return self.move_joints_smooth(TUCK_Q, gripper_pos, max_speed=max_speed)

    def record_park_pose(self) -> ArmState:
        arm = self.get_arm_state()
        self.park_q = arm.joint_angles
        self.park_gripper = (
            arm.gripper_position if arm.gripper_position is not None else 0.5
        )
        return arm

    def move_joints_smooth(
        self,
        target_q: Sequence[float],
        gripper_pos: float | None = None,
        *,
        max_speed: float = 0.40,
        rate_hz: float = 25.0,
        min_duration: float = 0.35,
    ) -> ArmState:
        """Cosine-interpolated joint trajectory capped at max_speed (rad/s)."""
        cur = self.get_arm_state()
        q0 = np.asarray(cur.joint_angles, dtype=float)
        q1 = np.asarray(target_q, dtype=float)
        g0 = cur.gripper_position if cur.gripper_position is not None else 0.5
        g1 = g0 if gripper_pos is None else float(gripper_pos)

        max_delta = float(np.max(np.abs(q1 - q0)))
        grip_delta = abs(g1 - g0)
        # Cosine profile peak velocity is (pi / 2) * (delta / T)
        T = max(
            min_duration,
            (np.pi / 2.0) * max_delta / max_speed,
            (np.pi / 2.0) * grip_delta / (max_speed * 2.0),
        )
        dt = 1.0 / rate_hz
        steps = max(2, int(np.ceil(T * rate_hz)))
        for i in range(1, steps + 1):
            s = i / steps
            alpha = 0.5 * (1.0 - np.cos(np.pi * s))
            q = q0 + alpha * (q1 - q0)
            g = g0 + alpha * (g1 - g0)
            cmd = ArmJointCommand(
                joint_angles=tuple(float(v) for v in q),
                gripper_position=float(g),
            )
            self._send_with_retry(
                lambda: self.node.send_command(self._wrap_arm(cmd), validity_s=5.0)
            )
            if self.debugger is not None and (i % 3 == 0 or i == steps):
                self.debugger.log_arm_state(q, g, target_angles=q1)
                self.debugger.log_cameras(
                    self.node.get_base_frame(), self.node.get_arm_frame()
                )
            time.sleep(dt)
        time.sleep(0.15)
        return self.get_arm_state()

    @staticmethod
    def _wrap_arm(cmd: ArmJointCommand):
        from pylekiwi.models import LekiwiCommand

        return LekiwiCommand(arm_command=cmd)

    def move_to_topdown(
        self,
        xyz: Sequence[float],
        gripper_pos: float | None = None,
        *,
        pitch_rad: float = np.pi / 2,
        wrist_roll: float = 0.0,
        max_speed: float = 0.40,
    ) -> ArmState:
        cur = self.get_arm_state()
        q_target = solve_topdown_ik(
            xyz,
            pitch_rad=pitch_rad,
            wrist_roll=wrist_roll,
            q_init=cur.joint_angles,
        )
        return self.move_joints_smooth(
            q_target, gripper_pos, max_speed=max_speed
        )

    def set_gripper(self, gripper_pos: float, *, max_speed: float = 0.50) -> ArmState:
        cur = self.get_arm_state()
        return self.move_joints_smooth(
            cur.joint_angles, gripper_pos, max_speed=max_speed, min_duration=0.3
        )

    def _send_with_retry(self, fn, retries: int = 4):
        for attempt in range(retries):
            try:
                return fn()
            except RuntimeError as e:
                if "lease" in str(e).lower() and attempt + 1 < retries:
                    self.node._lease = None
                    time.sleep(0.15)
                    continue
                raise

    def drive_base(
        self,
        x_vel: float = 0.0,
        y_vel: float = 0.0,
        theta_deg_vel: float = 0.0,
        duration_s: float = 0.5,
    ) -> None:
        dt = 0.05
        steps = max(1, int(round(duration_s / dt)))
        cmd = BaseCommand(x_vel=x_vel, y_vel=y_vel, theta_deg_vel=theta_deg_vel)
        if self.debugger is not None:
            self.debugger.log_base_cmd(x_vel, y_vel, theta_deg_vel)
        for step_idx in range(steps):
            try:
                self._send_with_retry(lambda: self.node.send_base_command(cmd))
            except RuntimeError as e:
                if "lease" in str(e).lower():
                    print(f"Warning: base command skipped due to WiFi latency: {e}")
                    break
                raise
            if self.debugger is not None and step_idx % 2 == 0:
                self.debugger.log_cameras(
                    self.node.get_base_frame(), self.node.get_arm_frame()
                )
            time.sleep(dt)
        if self.debugger is not None:
            self.debugger.log_base_cmd(0.0, 0.0, 0.0)
        try:
            self._send_with_retry(
                lambda: self.node.send_base_command(
                    BaseCommand(x_vel=0.0, y_vel=0.0, theta_deg_vel=0.0)
                )
            )
        except RuntimeError as e:
            if "lease" not in str(e).lower():
                raise
            # Host expires base commands automatically after base_command_validity_s (0.5s).
        time.sleep(0.2)

    def wait_fresh_frames(self, timeout_s: float = 2.0):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            b = self.node.get_observation("base", max_age_s=0.5)
            a = self.node.get_observation("arm", max_age_s=0.5)
            if b is not None and a is not None:
                if self.debugger is not None:
                    self.debugger.log_cameras(b.image, a.image)
                return b.image, a.image
            time.sleep(0.05)
        b_img = self.node.get_base_frame()
        a_img = self.node.get_arm_frame()
        if self.debugger is not None:
            self.debugger.log_cameras(b_img, a_img)
        return b_img, a_img

    def park(self) -> None:
        if self.park_q is not None:
            try:
                self.move_joints_smooth(
                    self.park_q, self.park_gripper, max_speed=0.40
                )
            except Exception as e:
                print(f"Warning: park failed: {e}")

    def close(self, *, park: bool = True) -> None:
        try:
            if park:
                self.park()
        finally:
            try:
                self.node.close()
            finally:
                signal.signal(signal.SIGINT, self._prev_sigint)
                signal.signal(signal.SIGTERM, self._prev_sigterm)
