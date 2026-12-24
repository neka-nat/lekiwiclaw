"""Continuous room-wide tissue-to-box collection loop for LeKiwi."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from lekiwiclaw.calibrate import load_calibration
from lekiwiclaw.perception import (
    Detection,
    arm_pixel_to_delta_xy,
    base_pixel_to_ground_xy,
    detect_box_in_base,
    detect_tissue_in_arm,
    detect_tissue_in_base,
)
from lekiwiclaw.robot import SafeLeKiwiClient, TUCK_Q

DetectorFn = Callable[[np.ndarray], Detection | None]
GraspVerifierFn = Callable[[np.ndarray], bool]


@dataclass
class CollectorConfig:
    host: str = "192.168.3.73"
    port: int = 7447
    max_items: int = 5
    floor_grasp_z: float = 0.025
    hover_z: float = 0.12
    carry_z: float = 0.16
    drop_z: float = 0.14
    grasp_x: float = 0.23
    grasp_y: float = 0.0
    box_drop_x: float = 0.24
    box_drop_y: float = 0.0
    grasp_closed_cmd: float = -0.08
    grasp_open_cmd: float = 0.95
    grasp_verify_threshold: float = 0.002
    max_grasp_retries: int = 3
    max_box_retries: int = 2
    max_roam_waypoints: int = 2
    roam_x_vel: float = 0.08
    roam_duration_s: float = 1.0
    search_rot_deg_vel: float = 25.0


class TrashCollector:
    """Searches for tissue trash, picks it up, and deposits it in a cardboard box."""

    def __init__(
        self,
        client: SafeLeKiwiClient,
        config: CollectorConfig | None = None,
        *,
        target_base_detector: DetectorFn | None = None,
        target_arm_detector: DetectorFn | None = None,
        container_base_detector: DetectorFn | None = None,
        grasp_verifier: GraspVerifierFn | None = None,
        target_label: str = "target",
        container_label: str = "container",
    ):
        self.client = client
        self.cfg = config or CollectorConfig()
        self.calib = load_calibration()
        self._target_base = target_base_detector or detect_tissue_in_base
        self._target_arm = target_arm_detector or detect_tissue_in_arm
        self._container_base = container_base_detector or detect_box_in_base
        self._grasp_verifier = grasp_verifier
        self._target_label = target_label
        self._container_label = container_label

    def search_for_target(
        self,
        detector: DetectorFn,
        label: str,
        *,
        max_steps: int = 18,
        roam_waypoints: int | None = None,
    ) -> Detection | None:
        """Rotate in place (and optionally roam forward) until detector finds target."""
        waypoints = (
            self.cfg.max_roam_waypoints if roam_waypoints is None else roam_waypoints
        )
        for wp in range(waypoints + 1):
            for step in range(max_steps):
                b_img, _ = self.client.wait_fresh_frames()
                if b_img is not None:
                    det = detector(b_img)
                    if det is not None:
                        print(
                            f"[search:{label}] Found at ({det.cx:.0f}, {det.cy:.0f}) area={det.area:.0f}"
                        )
                        if self.client.debugger is not None:
                            self.client.debugger.log_detection("base", label, det)
                        return det
                print(
                    f"[search:{label}] Waypoint {wp + 1}/{waypoints + 1} "
                    f"step {step + 1}/{max_steps}: rotating..."
                )
                self.client.drive_base(
                    theta_deg_vel=self.cfg.search_rot_deg_vel, duration_s=0.5
                )
                time.sleep(0.15)
            if wp < waypoints:
                print(
                    f"[search:{label}] Not found in place; roaming forward "
                    f"({wp + 1}/{waypoints})..."
                )
                self.client.drive_base(
                    x_vel=self.cfg.roam_x_vel, duration_s=self.cfg.roam_duration_s
                )
                time.sleep(0.2)
        return None

    def approach_target(
        self,
        detector: DetectorFn,
        label: str,
        *,
        target_x: float,
        target_y: float,
        tol_m: float = 0.055,
        max_iters: int = 12,
    ) -> bool:
        """Visual-servo the mobile base so target sits at (target_x, target_y)."""
        last_xy: tuple[float, float] | None = None
        for it in range(max_iters):
            b_img, _ = self.client.wait_fresh_frames()
            if b_img is None:
                continue
            det = detector(b_img)
            if det is None:
                if last_xy is not None and last_xy[0] <= target_x + 0.08:
                    print(f"[approach:{label}] Target at camera bottom edge (last={last_xy}); proceeding.")
                    return True
                print(f"[approach:{label}] Lost target at iter {it + 1}.")
                return False
            # Use bottom edge (ground contact) of bbox to avoid height-induced depth bias
            v_ground = float(det.bbox[1] + det.bbox[3])
            xy = base_pixel_to_ground_xy(
                det.cx,
                v_ground,
                cam_pitch_up_deg=self.calib.cam_pitch_up_deg,
                floor_z=self.calib.floor_z,
            )
            if xy is None:
                print(f"[approach:{label}] Target above horizon.")
                return False
            last_xy = xy
            if self.client.debugger is not None:
                self.client.debugger.log_detection(
                    "base", label, det, ground_xy=xy, floor_z=self.calib.floor_z
                )
            err_x = xy[0] - target_x
            err_y = xy[1] - target_y
            dist = float(np.hypot(err_x, err_y))
            print(
                f"[approach:{label}] iter={it + 1} ground=({xy[0]:.3f}, {xy[1]:.3f}) "
                f"err=({err_x:+.3f}, {err_y:+.3f})"
            )
            if dist <= tol_m:
                return True
            vx = float(np.clip(err_x * 0.8, -0.10, 0.10))
            vy = float(np.clip(err_y * 0.8, -0.10, 0.10))
            self.client.drive_base(x_vel=vx, y_vel=vy, duration_s=0.45)
        return False

    def pick_target(self) -> bool:
        """Hover, refine XY with wrist camera, descend, grasp, and verify lift."""
        for attempt in range(1, self.cfg.max_grasp_retries + 1):
            gx, gy = self.cfg.grasp_x, self.cfg.grasp_y
            print(f"[pick] Attempt {attempt}/{self.cfg.max_grasp_retries} hover ({gx:.3f}, {gy:.3f})")
            self.client.move_to_topdown(
                (gx, gy, self.cfg.hover_z), gripper_pos=self.cfg.grasp_open_cmd
            )
            _, a_img = self.client.wait_fresh_frames()
            if a_img is not None:
                det = self._target_arm(a_img)
                if det is not None:
                    if self.client.debugger is not None:
                        self.client.debugger.log_detection("arm", self._target_label, det)
                    dx, dy = arm_pixel_to_delta_xy(
                        det.cx, det.cy, target_px=self.calib.arm_target_px
                    )
                    gx = float(np.clip(gx + dx, 0.18, 0.27))
                    gy = float(np.clip(gy + dy, -0.06, 0.06))
                    print(f"[pick] Wrist servo refined to ({gx:.3f}, {gy:.3f})")
                    self.client.move_to_topdown(
                        (gx, gy, self.cfg.hover_z), gripper_pos=self.cfg.grasp_open_cmd
                    )

            self.client.move_to_topdown(
                (gx, gy, self.cfg.floor_grasp_z),
                gripper_pos=self.cfg.grasp_open_cmd,
                max_speed=0.30,
            )
            self.client.set_gripper(self.cfg.grasp_closed_cmd, max_speed=0.50)
            self.client.park_gripper = self.cfg.grasp_closed_cmd
            lifted = self.client.move_to_topdown(
                (gx, gy, self.cfg.carry_z),
                gripper_pos=self.cfg.grasp_closed_cmd,
                max_speed=0.35,
            )
            gpos = lifted.gripper_position or 0.0
            print(f"[pick] Post-lift gripper_position={gpos:.4f}")
            grasp_ok = gpos > self.cfg.grasp_verify_threshold
            if grasp_ok and self._grasp_verifier is not None:
                _, v_img = self.client.wait_fresh_frames()
                if v_img is not None:
                    grasp_ok = self._grasp_verifier(v_img)
                    print(f"[pick] Visual grasp verify={grasp_ok}")
            if grasp_ok:
                return True
            print("[pick] Grasp verification failed, retrying...")
            self.client.set_gripper(self.cfg.grasp_open_cmd, max_speed=0.50)
            self.client.park_gripper = self.cfg.grasp_open_cmd
        return False

    def deposit_in_container(self) -> bool:
        """Tuck with held target, locate container, approach, and drop inside."""
        self.client.tuck(gripper_pos=self.cfg.grasp_closed_cmd)
        aligned = False
        for attempt in range(1, self.cfg.max_box_retries + 1):
            if self.search_for_target(self._container_base, self._container_label) is None:
                print(
                    f"[deposit] Could not find {self._container_label} "
                    f"(attempt {attempt}/{self.cfg.max_box_retries})."
                )
            elif not self.approach_target(
                self._container_base,
                self._container_label,
                target_x=self.cfg.box_drop_x,
                target_y=self.cfg.box_drop_y,
                tol_m=0.09,
            ):
                print(
                    f"[deposit] Could not align with {self._container_label} "
                    f"(attempt {attempt}/{self.cfg.max_box_retries})."
                )
            else:
                aligned = True
                break
            if attempt < self.cfg.max_box_retries:
                print(f"[deposit] Stepping back to retry {self._container_label} search...")
                self.client.drive_base(x_vel=-0.08, duration_s=0.6)
                time.sleep(0.2)
        if not aligned:
            return False
        self.client.move_to_topdown(
            (self.cfg.box_drop_x, self.cfg.box_drop_y, self.cfg.drop_z),
            gripper_pos=self.cfg.grasp_closed_cmd,
            max_speed=0.35,
        )
        self.client.set_gripper(self.cfg.grasp_open_cmd, max_speed=0.50)
        self.client.park_gripper = self.cfg.grasp_open_cmd
        time.sleep(0.25)
        self.client.move_to_topdown(
            (self.cfg.box_drop_x, self.cfg.box_drop_y, 0.17),
            gripper_pos=self.cfg.grasp_open_cmd,
            max_speed=0.35,
        )
        self.client.tuck(gripper_pos=self.cfg.grasp_open_cmd)
        return True

    def run_loop(self) -> int:
        """Continuously find and dispose of up to max_items targets."""
        self.client.ensure_torque_on()
        self.client.park_q = TUCK_Q
        self.client.park_gripper = self.cfg.grasp_open_cmd
        self.client.tuck(gripper_pos=self.cfg.grasp_open_cmd)

        collected = 0
        for item_idx in range(1, self.cfg.max_items + 1):
            print(
                f"=== Item {item_idx}/{self.cfg.max_items}: "
                f"searching for {self._target_label} ==="
            )
            if self.search_for_target(self._target_base, self._target_label) is None:
                print(f"No more {self._target_label} detected in room.")
                break
            if not self.approach_target(
                self._target_base,
                self._target_label,
                target_x=self.cfg.grasp_x,
                target_y=self.cfg.grasp_y,
            ):
                print(f"Failed to approach {self._target_label}; continuing search.")
                continue
            if not self.pick_target():
                print(f"Failed to pick {self._target_label}; continuing search.")
                self.client.tuck(gripper_pos=self.cfg.grasp_open_cmd)
                continue
            if self.deposit_in_container():
                collected += 1
                print(f"Deposited item #{collected} into {self._container_label}.")
            else:
                print(f"Failed to deposit into {self._container_label}; stopping safely.")
                break
        return collected
