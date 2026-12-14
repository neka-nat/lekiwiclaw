---
name: lekiwi-camera-calibration
description: >-
  Calibrates LeKiwi base-camera upward pitch (cam_pitch_up_deg) and wrist-camera
  visual-servoing center (arm_target_px) using the SO-101 gripper FK as a 3D
  reference probe, saving results to .lekiwi_calibration.json. Use when switching
  to a different LeKiwi unit or remounting cameras.
---

# LeKiwi Camera Calibration

Use this skill when setting up a new LeKiwi unit or after remounting the base or
wrist camera, so `base_pixel_to_ground_xy` and `arm_pixel_to_delta_xy` stay
accurate.

## 1. Base Camera Pitch Calibration (`cam_pitch_up_deg`)

Because the LeKiwi base camera is mounted low (`z ≈ -0.031 m`) and tilted
slightly upward, even a 1–3° mount difference shifts floor-plane depth `x` by
several centimeters.

Run the automated gripper-FK probe:

```bash
.venv/bin/python -m lekiwiclaw.calibrate
```

What it does (`lekiwiclaw.calibrate.run_camera_calibration`):
1. Calls `SafeLeKiwiClient.ensure_torque_on()`.
2. Moves the gripper top-down to `(0.26, 0.0, 0.030)` (jaw tip `~0.095 m` below
   the `gripper` frame).
3. Detects the orange jaw tip's bottom row `v_tip` in the `base` camera
   (`detect_orange_jaw_tip`), computes `cam_pitch_up_deg` via
   `fit_base_pitch_from_tip`, and saves `.lekiwi_calibration.json`.
4. Parks the arm safely back to `TUCK_Q`.

> [!TIP]
> When projecting detected objects onto the floor with `base_pixel_to_ground_xy`,
> always pass the bounding box's **bottom edge** (`y + h`) rather than its
> vertical center `cy` so object height does not bias depth estimation.

## 2. Wrist Camera Center Offset (`arm_target_px`)

The wrist camera is mounted laterally on the gripper (`+y` side) and angled
slightly inward:
1. Hover at `z = 0.12 m` (`hover_z = 0.12`) above a small target placed at
   `(0.23, 0.0)` and capture an `arm` camera frame.
2. Note the pixel `(cx, cy)` where the target centered under the jaws appears
   (default `(320.0, 320.0)`), and update `"arm_target_px"` in
   `.lekiwi_calibration.json`.
3. `TrashCollector` automatically loads `.lekiwi_calibration.json` on startup.
