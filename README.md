# SO-101 rod arm on a drone: visual servoing and wall hover

An SO-101 arm hangs under a drone, its gripper replaced by a sixth joint and a
straight rod (the **rod arm**). A D435 on the arm watches a printed AprilTag wall.
When the operator clicks a point in the ground station, the arm holds the rod's
face a few millimetres off it, perpendicular to the wall, while the drone moves.
The same camera can also hold the drone at the wall (**wall hover**, PX4
Offboard). It all runs on a Jetson Orin Nano in Docker, controlled from a laptop
over Herelink. The earlier **gripper arm** code, the IK library and a MuJoCo
simulation are here too.

| Document | Covers |
|---|---|
| [ROD_ARM_GUIDE.md](ROD_ARM_GUIDE.md) | rod arm setup, calibration, running `rod_servo`, troubleshooting |
| [JETSON_RUN.md](JETSON_RUN.md) | the flight procedure, step by step |
| [WRIST_ROD_NOTES.md](WRIST_ROD_NOTES.md) | rod arm hardware: geometry, joint zeros, limits, servo calibration; which old scripts must not run on it |

## 1. Setup

Run every script as a module from the repo root (`python -m real.rod_servo`,
not `python real/rod_servo.py`), so that `so101` and `real` import as packages.

You need `numpy` and `opencv-python`. For the arm you also need
[LeRobot](https://github.com/huggingface/lerobot)`[feetech]` (motor driver only;
pinned commit in the [Dockerfile](Dockerfile)) and `pyrealsense2`. The hover
needs `pymavlink`, the plots `matplotlib`, and the MuJoCo scripts in `legacy/` need `mujoco` and `flask`.
The ground station needs only numpy and OpenCV, plus LeRobot for a leader arm.

## 2. How it fits together

```
                       Jetson (Docker, compose.yaml)                          laptop
 D435 ─USB3─►  real.arm_guard ─► real.rod_servo ──── UDP 5005 commands ◄──── real.ground_station
                                   │  │  │      ──── H.264 UDP 5600 ───────►   (+ leader arm, teleop)
 arm  ◄─USB── servos 1–6 ◄─────────┘  │  │            over Herelink
                                      │  └── UDP 5007 ─► real.wall_hover ── UDP 5008 ──► real.hover_viz
                                      └── plan logs        └── MAVLink ─► PX4: Offboard setpoints
```

- **`rod_servo`** places the wall from the tags in view and fits its plane to
  depth. It plans a wall-safe path to a perpendicular contact and follows the
  point as the wall moves.
- **`arm_guard`** takes the arm home if rod_servo crashes or hangs.
- **`wall_hover`** turns rod_servo's measurements into PX4 position setpoints.

## 3. Code map

| Folder | Purpose | Key files |
|---|---|---|
| `so101/` | core library, no hardware: kinematics, wall-safe planning, tag and wall geometry | `ik.py` (FK/IK for both arms), `wall_collision.py` (wall-safe paths, depth wall tracking) |
| `real/` | everything that runs on the drone or the ground station: the rod arm, its calibration, the wall hover, the ground link | `rod_servo.py` (the visual servo), `arm_guard.py`, `wall_hover.py`, `ground_station.py` |
| `tools/` | one-off utilities: printing boards, camera and link checks, benchmarks, Jetson monitoring | `make_tag_board.py` (the boards to print) |
| `legacy/` | the gripper arm and its MuJoCo simulation; imports current code, never the other way round | none |
| `models/` | robot models: the rod arm, the gripper arm it was derived from, shared meshes | `so101_rod.urdf` |
| `calibration/` | per-arm calibration, the home pose, the printable boards | `tag_robot_calibration.json` (camera→base), `home_pose.json`, `wall_board.pdf` |
| `bench/` | planning benchmark scenarios and results (`tools/bench_plan.py`) | none |
| `logs/` | run recordings, not in git | none |

## 4. Ground station

How to run the arm: [ROD_ARM_GUIDE.md §3](ROD_ARM_GUIDE.md#3-running-the-visual-servo)
(local) and [JETSON_RUN.md](JETSON_RUN.md) (on the drone). Besides START and
clicking the wall, the ground station has **RELEASE** (drop the target), **STOP**
(home now, refuse targets until START), **TELEOP** / **AUTO** (follow the leader
arm / back to targets), **HOVER** / **HOVER OFF** (§6) and **QUIT**. If no
heartbeat arrives for 3 s, that counts as STOP.

## 5. Jetson + Herelink deployment

The start / stop commands are in [JETSON_RUN.md](JETSON_RUN.md). VIO has
priority: its D456 and FTDI cable (`/dev/ttyUSB0`) are refused by the arm's code.
[compose.yaml](compose.yaml) mounts `calibration/` and `logs/` from the host.

```bash
# network, once per boot (air unit .10, ground unit .11 / 192.168.42.129 to the laptop)
sudo ip addr add 192.168.144.20/24 dev enP8p1s0              # Jetson
sudo ip route replace 192.168.42.0/24 via 192.168.144.11     # Jetson
sudo ip route add 192.168.144.0/24 via 192.168.42.129        # laptop, after USB tethering is on (redo if it restarts)
```

- **Video**: H.264 over UDP 5600 (1280×720, 2.5 Mbit/s). MJPEG on port 8080 is
  the fallback.
- **RC emergency stop**: set `ARM_MAVLINK_URL` to the arm's own MAVLink endpoint
  (never the VIO cable). RC channel 8 low then means home.
- **Load**: rod_servo prints a `perf:` line every 5 s. `tools/monitor_jetson.py`
  records the whole Jetson.

## 6. Drone wall hover

Fly to the wall in Position mode with the board in view, then press **HOVER**.
`wall_hover` switches PX4 to Offboard and runs two PIDs. The **depth** PID holds
0.5 m off the wall plane. The **tag** PID holds the tag nearest the image centre
where it was at the click. HOVER OFF, link loss or `docker stop wall-hover` hand
the drone back in Position mode, and the pilot can take over at any time. It
gives up after 3 s without the tag and backs off below 0.25 m. It moves slowly,
at most 0.15 m/s.

Running it, dry run first (PX4 only read), and watching it live:
[JETSON_RUN.md §3](JETSON_RUN.md#3-drone-hover-dry-run-watched-live-nothing-sent-to-px4).
Offline: `python -m real.wall_hover --self-test`. Afterwards:
`python -m real.plot_hover logs/hover-<time>.jsonl`. Check these PX4 parameters before flying it: `COM_OF_LOSS_T`, `COM_OBL_RC_ACT`
(0: Position), `COM_RC_OVERRIDE`.

## 7. Gripper arm and simulation (legacy)

The original 5-DOF arm with a D435 looking down. The code still works on that
hardware.

```bash
python -m legacy.collect_calibration_data && python -m legacy.calibrate_transform   # red-circle hand-eye calibration
python -m legacy.visual_servo [--single]     # follow a red circle (type its ID + Enter)
python -m legacy.tag_servo                   # touch AprilTag grid points (check first: python -m legacy.apriltag_grid)
python -m legacy.web_ik_control [--scene inverted]   # MuJoCo + web sliders at http://127.0.0.1:5000
python -m legacy.mujoco_ik_demo x y z        # IK to a point in MuJoCo
python -m legacy.test_path_planning          # planned path to a random point in the hanging scene
```
