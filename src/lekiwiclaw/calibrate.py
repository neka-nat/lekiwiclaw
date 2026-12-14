"""LeKiwi base & wrist camera calibration utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from lekiwiclaw.kinematics import gripper_fk
from lekiwiclaw.robot import SafeLeKiwiClient, TUCK_Q

CALIBRATION_FILE = Path(".lekiwi_calibration.json")


@dataclass
class LeKiwiCameraCalibration:
    cam_pitch_up_deg: float = 10.0
    floor_z: float = -0.105
    arm_target_px: tuple[float, float] = (320.0, 320.0)


def load_calibration(path: Path = CALIBRATION_FILE) -> LeKiwiCameraCalibration:
    if not path.exists():
        return LeKiwiCameraCalibration()
    data = json.loads(path.read_text(encoding="utf-8"))
    return LeKiwiCameraCalibration(
        cam_pitch_up_deg=float(data.get("cam_pitch_up_deg", 10.0)),
        floor_z=float(data.get("floor_z", -0.105)),
        arm_target_px=tuple(float(v) for v in data.get("arm_target_px", (320.0, 320.0))),
    )


def save_calibration(
    calib: LeKiwiCameraCalibration, path: Path = CALIBRATION_FILE
) -> Path:
    path.write_text(json.dumps(asdict(calib), indent=2) + "\n", encoding="utf-8")
    return path


def fit_base_pitch_from_tip(
    tip_xyz: tuple[float, float, float],
    v_tip: float,
    *,
    height: int = 480,
    fovy_deg: float = 70.0,
    cam_xyz: tuple[float, float, float] = (0.1016, 0.0, -0.0309),
) -> float:
    """Estimate upward base-camera pitch (deg) from a known jaw-tip 3D point and image row."""
    cy = height / 2.0
    fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg / 2.0))
    # Ray angle below optical center in camera frame
    theta_img = float(np.arctan2(v_tip - cy, fy))
    # Physical angle below horizontal from camera to jaw tip
    dx = tip_xyz[0] - cam_xyz[0]
    dz = tip_xyz[2] - cam_xyz[2]
    theta_phys = float(np.arctan2(-dz, dx))
    return float(np.rad2deg(theta_img - theta_phys))


def detect_orange_jaw_tip(bgr: np.ndarray) -> tuple[float, float] | None:
    """Detect the bottom-most pixel (u, v) of the orange jaw in base camera."""
    h, w = bgr.shape[:2]
    # Restrict to center horizontally to avoid the left-side wrist camera bracket
    x0, x1 = int(w * 0.30), int(w * 0.70)
    roi = bgr[:, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, np.array([0, 90, 90]), np.array([24, 255, 255]))
    ys, xs = np.where(orange > 0)
    if len(ys) < 50:
        return None
    v_max = int(np.max(ys))
    # Average u across the bottom 5 rows of the jaw tip
    bottom_xs = xs[ys >= v_max - 5]
    return (float(np.mean(bottom_xs) + x0), float(v_max))


def run_camera_calibration(
    host: str = "192.168.3.73",
    port: int = 7447,
    *,
    output_path: Path = CALIBRATION_FILE,
) -> LeKiwiCameraCalibration:
    """Move the gripper to a reference pose and calibrate base camera pitch."""
    client = SafeLeKiwiClient(host=host, port=port)
    client.park_q = TUCK_Q
    client.park_gripper = 0.95
    try:
        client.ensure_torque_on()
        # Probe at x=0.26, y=0.0, z_gripper=0.030 (jaw tip ~0.095 m below gripper)
        st = client.move_to_topdown((0.26, 0.0, 0.030), gripper_pos=0.0, max_speed=0.40)
        tf = gripper_fk(st.joint_angles, st.gripper_position)
        jaw_tip_xyz = (float(tf.pos[0]), float(tf.pos[1]), float(tf.pos[2] - 0.095))
        b_img, _ = client.wait_fresh_frames()
        calib = load_calibration(output_path)
        if b_img is not None:
            tip_px = detect_orange_jaw_tip(b_img)
            if tip_px is not None:
                pitch = fit_base_pitch_from_tip(jaw_tip_xyz, tip_px[1])
                calib.cam_pitch_up_deg = round(pitch, 2)
                print(
                    f"Calibrated base cam_pitch_up_deg={calib.cam_pitch_up_deg:.2f} "
                    f"from tip_px={tip_px}"
                )
        save_calibration(calib, output_path)
        print(f"Saved calibration to {output_path}")
        return calib
    finally:
        client.close(park=True)


if __name__ == "__main__":
    run_camera_calibration()
