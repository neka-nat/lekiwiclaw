"""Lightweight OpenCV perception and floor projection for LeKiwi."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    cx: float
    cy: float
    area: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)


def base_pixel_to_ground_xy(
    u: float,
    v: float,
    *,
    width: int = 640,
    height: int = 480,
    fovy_deg: float = 70.0,
    cam_xyz: tuple[float, float, float] = (0.1016, 0.0, -0.0309),
    cam_pitch_up_deg: float = 10.0,
    floor_z: float = -0.105,
) -> tuple[float, float] | None:
    """Project a base-camera pixel (u, v) onto the floor plane in base frame."""
    cx = width / 2.0
    cy = height / 2.0
    fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg / 2.0))
    # Ray in camera frame (forward=+x, left=+y, up=+z)
    rx0 = 1.0
    ry = -(u - cx) / fy
    rz0 = -(v - cy) / fy
    # Rotate optical axis upward by cam_pitch_up_deg around +y
    pitch = np.deg2rad(cam_pitch_up_deg)
    cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
    rx = rx0 * cp - rz0 * sp
    rz = rx0 * sp + rz0 * cp
    if rz >= -0.01:
        return None
    t = (floor_z - cam_xyz[2]) / rz
    if t <= 0:
        return None
    return (float(cam_xyz[0] + t * rx), float(cam_xyz[1] + t * ry))


def _largest_contour(
    mask: np.ndarray,
    *,
    min_area: float,
    max_area: float,
    max_w: int | None = None,
    max_h: int | None = None,
    y_offset: int = 0,
) -> Detection | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Detection | None = None
    best_area = 0.0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if max_w is not None and w > max_w:
            continue
        if max_h is not None and h > max_h:
            continue
        if area > best_area:
            best_area = area
            best = Detection(
                cx=x + w / 2.0,
                cy=y + h / 2.0 + y_offset,
                area=area,
                bbox=(x, y + y_offset, w, h),
            )
    return best


def detect_tissue_in_base(bgr: np.ndarray) -> Detection | None:
    """Detect crumpled white tissue in the lower floor region of base camera."""
    h, w = bgr.shape[:2]
    y_start = int(h * 0.52)
    roi = bgr[y_start:, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Bright, low-saturation white tissue (tighter V/S to avoid sunlit carpet)
    mask = cv2.inRange(hsv, np.array([0, 0, 215]), np.array([180, 42, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return _largest_contour(
        mask,
        min_area=350.0,
        max_area=22000.0,
        max_w=260,
        max_h=200,
        y_offset=y_start,
    )


def detect_box_in_base(bgr: np.ndarray) -> Detection | None:
    """Detect a cardboard box (tan/brown) in the base camera."""
    h, w = bgr.shape[:2]
    y_start = int(h * 0.45)
    roi = bgr[y_start:, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Cardboard tan/brown hue (8..26 in OpenCV 0..180, S >= 55 to exclude beige carpet)
    mask = cv2.inRange(hsv, np.array([8, 55, 65]), np.array([26, 175, 220]))
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return _largest_contour(
        mask, min_area=2500.0, max_area=float(w * h * 0.55), y_offset=y_start
    )


def detect_tissue_in_arm(bgr: np.ndarray) -> Detection | None:
    """Detect white tissue in the wrist camera, masking out orange jaws & chassis."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # White/cream tissue: high value, low saturation
    white = cv2.inRange(hsv, np.array([0, 0, 210]), np.array([180, 42, 255]))
    # Exclude orange gripper jaws (bottom region & orange hue)
    orange = cv2.inRange(hsv, np.array([0, 80, 80]), np.array([25, 255, 255]))
    white = cv2.bitwise_and(white, cv2.bitwise_not(orange))
    # Mask bottom jaw base and left omniwheel corner
    white[int(h * 0.85) :, :] = 0
    white[int(h * 0.65) :, : int(w * 0.22)] = 0
    kernel = np.ones((5, 5), np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
    return _largest_contour(
        white, min_area=500.0, max_area=30000.0, max_w=280, max_h=240
    )


def arm_pixel_to_delta_xy(
    cx: float,
    cy: float,
    *,
    width: int = 640,
    height: int = 480,
    target_px: tuple[float, float] = (320.0, 320.0),
    meters_per_px: float = 0.00035,
    max_step_m: float = 0.04,
) -> tuple[float, float]:
    """Convert wrist-camera pixel offset to a bounded (dx, dy) correction in base frame.

    In the wrist camera at top-down hover:
      +x_img (right) corresponds to -y_base (robot right)
      +y_img (down)  corresponds to +x_base (robot forward)
    """
    dx = float(np.clip((cy - target_px[1]) * meters_per_px, -max_step_m, max_step_m))
    dy = float(np.clip(-(cx - target_px[0]) * meters_per_px, -max_step_m, max_step_m))
    return (dx, dy)
