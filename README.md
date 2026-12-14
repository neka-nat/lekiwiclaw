# lekiwiclaw

A robotics project using [pylekiwi](https://github.com/neka-nat/pylekiwi) (over Zenoh) and [Antigravity (`agy`)](https://github.com/google-deepmind/robotics-antigravity-plugin) to search for tissue trash in a room with a LeKiwi mobile manipulator, pick it up safely, and deposit it into a target box or container.

## Prerequisites

1. **Robot Host (`pylekiwi`)**:
   - Run the `pylekiwi` host node (`HostControllerNode`) on your LeKiwi robot (default endpoint example: `192.168.3.73:7447`).
2. **Client Environment**:
   - Python >= 3.14 and `uv`
   - Install dependencies:
     ```bash
     uv sync
     ```
3. **Antigravity Robotics Plugin**:
   - This repository relies on the safety rules and manipulation skills provided by the Antigravity Robotics plugin. Please install it first by following the instructions at:
   - https://github.com/google-deepmind/robotics-antigravity-plugin

## Calibration (Run First)

Before running collection for the first time (or when switching to a different LeKiwi unit / remounting cameras), run camera calibration first so floor-plane distance estimation and wrist visual-servoing are accurate:

```bash
.venv/bin/python -m lekiwiclaw.calibrate
```

This probes a known gripper FK position, estimates the base camera's upward pitch (`cam_pitch_up_deg`), and saves `.lekiwi_calibration.json` (automatically loaded by `TrashCollector`). You can also ask `agy` to calibrate using the `.agents/skills/lekiwi-camera-calibration/SKILL.md` skill.

## Usage

### 1. Interactive / Autonomous Control with `agy`

Launch `agy` from the repository root (the project-local skill `.agents/skills/lekiwi-trash-collect/SKILL.md` is discovered automatically):

```bash
cd lekiwiclaw
agy
```

Or pass an initial prompt directly:

```bash
agy -i "Search the room for tissue trash with LeKiwi at 192.168.3.73:7447 and drop it into the cardboard box."
```

For long-running autonomous collection, prefix your prompt with `/goal` in the `agy` chat.

### 2. Direct CLI Execution (`lekiwiclaw`)

Run the continuous search-and-collect loop directly:

```bash
.venv/bin/lekiwiclaw --host 192.168.3.73 --port 7447 --max-items 5
```

- `--host`: LeKiwi Zenoh host IP address (default: `192.168.3.73`)
- `--port`: Zenoh port (default: `7447`)
- `--max-items`: Maximum number of items to collect in one run (default: `5`)

## Project Structure

- `src/lekiwiclaw/robot.py`: `SafeLeKiwiClient` (automatic torque-on, cosine-interpolated joint motion, `TUCK_Q` travel pose, and automatic park-on-exit / `Ctrl+C` recovery)
- `src/lekiwiclaw/kinematics.py`: Forward kinematics and top-down 5-DOF inverse kinematics (`solve_topdown_ik`) from the SO-101 MJCF model
- `src/lekiwiclaw/perception.py`: Tissue and cardboard box detection on base/wrist cameras, floor-plane projection (`base_pixel_to_ground_xy`), and wrist visual-servoing (`arm_pixel_to_delta_xy`)
- `src/lekiwiclaw/calibrate.py`: Base/wrist camera calibration (`run_camera_calibration`) saving `.lekiwi_calibration.json`
- `src/lekiwiclaw/collector.py`: `TrashCollector` continuous loop (`search -> approach -> grasp & lift check -> locate box -> deposit -> park`)
- `.agents/skills/lekiwi-trash-collect/SKILL.md`: Workspace skill definition for `agy`
- `.agents/skills/lekiwi-camera-calibration/SKILL.md`: Camera calibration skill definition for `agy`

## Safety & Tuning Notes

- Press `Ctrl+C` (`SIGINT`) at any time to abort; `SafeLeKiwiClient` smoothly parks the arm to `TUCK_Q` before closing the session.
- Depending on room lighting and container height, tune the HSV thresholds in `src/lekiwiclaw/perception.py` and `drop_z` in `src/lekiwiclaw/collector.py` (e.g., `>= 0.16 m` to clear tall cups, `0.11–0.14 m` for low cardboard boxes).
