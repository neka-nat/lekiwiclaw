---
name: lekiwi-trash-collect
description: >-
  Guides controlling a physical LeKiwi robot over Zenoh via pylekiwi and
  lekiwiclaw to search for tissue trash in a room, grasp it safely, and deposit
  it into a target box or container. Use when operating or scripting LeKiwi
  manipulation or room-cleaning tasks.
---

# LeKiwi Continuous Trash Collection (`lekiwiclaw`)

Use `lekiwiclaw` (built on `pylekiwi` over Zenoh) together with
`physical_robot_safety.md` when controlling the physical LeKiwi robot.

## Quick Start

Run the continuous search-and-collect loop:

```bash
.venv/bin/lekiwiclaw --host 192.168.3.73 --port 7447 --max-items 5
```

## Key Modules

- `lekiwiclaw.kinematics`:
  - `solve_topdown_ik(xyz, pitch_rad=np.pi/2, wrist_roll=0.0)` solves 5-DOF
    top-down IK for `lekiwi_so101_new_calib.xml`.
  - Reachable top-down sweet spot on the carpet: `x in [0.19, 0.27] m`,
    `y in [-0.06, +0.06] m`, `floor_grasp_z ≈ 0.025 m`, `drop_z ≈ 0.14–0.16 m`.
- `lekiwiclaw.robot`:
  - `SafeLeKiwiClient` wraps `ClientControllerWithCameraNode` with:
    - `ensure_torque_on()` via `ArmCalibrationRequest(action="torque_on")`
    - `tuck()` (`TUCK_Q = (-0.17, -1.29, 1.06, 1.24, 0.05)`) to keep the arm
      clear of the `base` camera FOV during search and navigation
    - `move_joints_smooth()` (cosine interpolation `<= 0.40 rad/s`, `validity_s=5.0`)
    - `drive_base()` with Zenoh lease-expiry retry for WiFi jitter
    - Automatic `park()` in `close()` and `SIGINT`/`SIGTERM` handlers
- `lekiwiclaw.perception`:
  - `detect_tissue_in_base`, `detect_box_in_base`, `detect_tissue_in_arm`
  - `base_pixel_to_ground_xy` projects `base` camera pixels onto the floor
    (`z = -0.105 m`) in the robot base frame.
  - `arm_pixel_to_delta_xy` converts wrist-camera offsets to `(dx, dy)` steps.
- `lekiwiclaw.collector`:
  - `TrashCollector.run_loop()` executes `search -> approach -> pick ->
    verify grasp (gripper > 0.004 rad) -> find box -> deposit -> park`.

## Safety & Calibration Notes

1. Always verify `torque_enabled` via `ensure_torque_on()` before commanding arm
   motion.
2. Keep `TUCK_Q` while rotating or driving the mobile base so the arm does not
   occlude `base` camera or collide with containers.
3. For tall/lightweight containers (like cups), release above the rim
   (`z >= 0.16 m`) rather than descending into the rim; for low wide boxes,
   `z ≈ 0.11–0.14 m` clears the walls safely.
4. Always verify grasp success via `gripper_position` and/or post-lift camera
   frames before driving to the drop target.
