# SO-101 Arm: IK, Simulation, and Visual Servoing

IK, MuJoCo simulation, and a real-arm pipeline (hand-eye calibration → visual
servoing) for the SO-101 robot arm.

## 1. Layout

```
so101/        Core library: IK solver, path planning, red-circle and AprilTag grid detectors
models/       URDF / MJCF robot models, MuJoCo scenes, STL meshes
calibration/  Camera↔robot calibration data, LeRobot motor calibration backups
sim/          MuJoCo simulation scripts
real/         Real-arm scripts (calibration, visual servoing, IK tests)
tools/        Camera viewer and motor diagnostics / PID tuning
```

Run every script **as a module from the repo root**, e.g.
`python -m sim.web_ik_control`. Running a script directly by file path
(`python sim/web_ik_control.py`) fails because Python can't find the `so101`
package.

## 2. Background: LeRobot and the SO-101

[LeRobot](https://github.com/huggingface/lerobot) is Hugging Face's
open-source robotics library. It provides hardware drivers, teleoperation,
dataset recording, and policy training for low-cost arms. The **SO-101** is
one of these arms. It has 5 arm joints plus a gripper, and each joint is a
Feetech STS3215 serial-bus servo. It ships as a *leader* arm, which you move
by hand, and a *follower* arm, which copies the leader's motion.

This repo uses LeRobot only as the follower's driver
(`lerobot.robots.so_follower.SO101Follower`). It reads joint angles, sends
joint targets, and writes motor registers such as PID gains. Kinematics,
planning, and vision are all implemented here.

Kinematics conventions: the model is `models/so101_new_calib.urdf`, which was
generated with onshape-to-robot. Each joint's zero is at the middle of its
range, which matches LeRobot's calibration. The IK solver works in the arm's
**base frame**, in meters. The 5 arm joints are `shoulder_pan`,
`shoulder_lift`, `elbow_flex`, `wrist_flex`, and `wrist_roll`. The gripper is
not part of the IK chain.

## 3. Simulation

Models (`models/`):

- `scene.xml`: table-mounted arm with a floor and 5 test walls
  (front/left/right/above/below), sized to fit inside the reachable
  workspace.
- `scene_inverted.xml`: the same arm mounted overhead (hanging down), with a
  mount bracket and the 5 walls repositioned for this workspace.

Features:

| Command | What it does |
|---|---|
| `python -m so101.ik [x y z]` | IK self-test (random reachable targets), or solve a single target |
| `python -m sim.mujoco_ik_demo x y z [--scene inverted] [--no-viewer]` | Solve IK and drive the MuJoCo arm to the target |
| `python -m sim.web_ik_control [--scene inverted]` | Web control panel at `http://127.0.0.1:5000`: live IK sliders, servo load and wall contact-force readouts |
| `python -m so101.path_planning` | Path-planning self-test (no MuJoCo needed) |
| `python -m sim.test_path_planning [--trials N] [--no-viewer]` | Pick a random point inside the walls of the inverted scene and move the closed gripper tip there along the planned path |

## 4. Real arm: calibration → visual servoing

Hardware: an SO-101 follower on `/dev/ttyACM0`, an Intel RealSense (D435)
mounted **above the arm looking down**, and one or more red circular targets.
Plug the camera into a USB 3 port; over USB 2 the 30 fps color + depth modes
are not available.

**Workflow at a glance**: run everything from the repo root in the `lerobot`
env (`conda activate lerobot`).

- Step 0, check the hardware: once per setup.
- Steps 1–2, calibrate camera → robot: after moving the camera or changing
  `so101/camera_config.py`.
- Step 3, visual servoing: every run.

**Step 0: check the hardware**

```
python -m tools.realsense_viewer          # camera works, depth looks sane
python -m so101.red_circle_detector       # every red circle detected + ID'd (type ID + Enter to print its XYZ; m = HSV mask)
python -m real.print_current_pose         # arm connects; joint angles + FK tip position look right
python -m real.save_home_pose             # save the current arm pose as the home pose (calibration/home_pose.json)
```

`visual_servo` first steps the arm to the saved home pose, so every run
starts from the same configuration.

Optional: `python -m real.test_ik_real 0.20 0.0 0.15` moves the arm slowly to
a single IK target to confirm IK matches the real arm.

**Step 1: collect calibration points**

```
python -m real.collect_calibration_data
```

Torque is off during this step, so you move the arm by hand. Keep only one red
circle in view: this script uses the largest detected circle, not the IDs.
Put the tip on the red circle, wait for a *confirmed* detection, and press
`SPACE`/`c`. Each
capture records the circle's position in the camera frame and the tip's
position in the base frame (from FK). Move the circle between captures and
spread the points out in 3D, not all at one height. Collect at least 6–8
points, preferably 10 or more. Press `q` to save to
`calibration/calibration_points.json`.

**Step 2: solve the camera → base transform**

```
python -m real.calibrate_transform
```

This fits a rigid transform (R, t) with Kabsch and writes it to
`calibration/camera_robot_calibration.json`. It prints each point's residual.
If it warns that `max > 2cm`, one of the captures is probably bad (for
example a misread circle). Recollect in that case.

**Step 3: visual servoing**

```
python -m real.visual_servo [--max-step-deg 2] [--smoothing 0.3] [--max-jump-m 0.08]
                            [--clearance 0.03] [--standoff 0.01]
                            [--home-after-s 3] [--keep-target-s 10] [--single]
```

With `--single` there is no ID selection: the largest red circle in view is
tracked as soon as it is confirmed, and kept while it stays in view; another
circle is picked only while it is hidden. The rest of this section describes
the default (select-by-ID) mode.

Typical session:

1. Start the script. The arm steps to the home pose and waits; the terminal
   prints the visible circle IDs once a second.
2. Click the video window so it has keyboard focus, type the ID of the
   circle to follow (e.g. `2`), and press `Enter`. That circle turns green
   and the arm starts tracking it.
3. To switch, type another ID + `Enter`. To stop tracking, type `0` +
   `Enter`; the arm holds, then returns home.
4. Press `Esc` to return home and quit.

Controls (in the video window):

| Key | Action |
|---|---|
| digits, `Backspace` | type / edit a target ID (shown at the bottom of the window) |
| `Enter` | track the typed ID; `0` + `Enter` releases the target |
| `w` | drop the wall estimate and re-acquire it through the target |
| `Esc` | step straight back to home (not wall-aware), then quit |

Each circle keeps its ID (`#1`, `#2`, ...) across frames. Switching targets
re-fits the wall through the new circle before planning to it. If the selected
circle is hidden, the arm holds and after `--home-after-s` (3 s) returns home,
but the selection is kept: if the circle reappears near where it was within
`--keep-target-s` (default 10 s), it keeps its ID and tracking resumes without
re-entering it. After that the selection is cleared.

Each loop iteration: detect all circles and match them to their IDs → apply
(R, t) to the selected one to get the base-frame position → plan a wall-safe
joint path to it → step the arm along that path.
If the circle is lost or no safe path exists, the arm holds its last pose;
after `--home-after-s` (default 3 s) it returns to the home pose, along a
wall-safe path when the wall is known and straight in joint space when it is
not.

Wall avoidance (`so101/wall_collision.py`): the target is on a flat wall, and
a straight joint move between two IK solutions can swing the elbow or forearm
through it. The wall may move, so its plane is re-fit from the depth image
every frame (~4 ms): acquired with RANSAC through the target on the first
detection, then tracked within 5 cm of its last position (no target needed),
with the arm's own points masked out using FK. Each plan tries several IK
solutions and several path shapes (direct, back away from the wall first,
detour via home) and executes the cheapest one whose densely sampled arm
skeleton stays `--clearance` away from the wall (the last 5 cm of the gripper
needs only `--standoff / 2`). When the wall moves, the rest of the running
path is re-checked and replanned if unsafe; if the wall pushes into the arm's
clearance, the arm backs away along the wall normal. The tip is aimed
`--standoff` in front of the target. Press `w` to drop the wall estimate and
re-acquire it. Self-test without hardware: `python -m so101.wall_collision`.

Safety measures:

- `--max-step-deg` limits how far the command advances along the planned path
  per tick, with all joints moving together so the arm stays on the checked
  path; it pauses while the arm lags more than `--max-lag-deg` behind.
- `--max-jump-m` rejects detections that jump too far from the last target.
- `--smoothing` applies an EMA filter to the target.

At startup the script raises the PID gains (P, I, D) on `shoulder_lift` to
(25, 15, 32) and on `elbow_flex` to (20, 15, 32) to counter gravity droop. Hold the circle still
at first and check that the arm settles smoothly before you move it. Press
`Esc` to step the arm straight back to the home pose (not wall-aware) and
quit, which also releases torque. Ctrl-C in the terminal quits without
homing.

**Remote operation (ground station)**

When the arm's computer (e.g. a Jetson on a drone) has no screen, watch the
video and command the arm from another computer. The servo loop still runs
on the robot computer; the link only carries the video down and small
commands up. Section 5 sets this up on the Jetson over Herelink; on a plain
network (WiFi, Ethernet) it is:

```
# robot computer
python -m real.visual_servo --remote udp:5005 --stream-port 8080 --display none

# operator's computer (needs only opencv-python + numpy)
python -m real.ground_station --video http://<robot-ip>:8080/stream.mjpg --link udp:<robot-ip>:5005
```

The arm starts at home, **stopped**: click **START**, then click a circle
(on the video, or its `#ID` button) to follow it. The robot picks the circle nearest the click and draws it thick
green, which confirms the selection. Clicking another circle switches
targets. **STOP**: the target is released, the arm returns home now, and
targets are refused (`not started`) until the next **START**. Every command
is a button under the video, grayed out while the robot would refuse it. The status bar under
the video shows the link, `ARM: STOPPED / STARTED / RC STOP`, the followed
and visible IDs, and the result of each command.

| Button (ground station) | Action |
|---|---|
| START | targets may be selected from now on |
| STOP | release the target and return home now |
| TELEOP | the arm follows the leader arm (needs `--leader-port`; only while started) |
| AUTO | (in teleop) back to targets: the arm holds, then returns home unless a circle is picked |
| click on the video | follow the circle under the cursor (only while started; not while the video is stale) |
| RELEASE | release the target and return home now; still started (sent as STOP then START) |
| QUIT (or `q` / `Esc`) | quit the ground station (the robot stops, see below) |

**Teleop (leader arm).** Plug the SO-101 leader arm into the operator's
computer and pass its port: `--leader-port /dev/ttyACM0` (calibration:
`calibration/lerobot/my_awesome_leader_arm.json`; this needs the `lerobot`
env). The ground station then streams the leader's joint angles at 30 Hz,
and **TELEOP** (after **START**) switches the arm to follow them, gripper included: first
slowly (`--max-step-deg`) until it has caught up with the leader, then at up
to `--teleop-step-deg` (default 4°) per tick. Before **TELEOP**, hold the leader
near the arm's pose and keep it still while the arm aligns. There is no wall
avoidance in teleop: steer by the video. If the leader frames stop (leader
unplugged) the arm holds; after `--link-timeout-s` that is a stop. **AUTO**
goes back to targets; **STOP** sends the arm home now. Outside teleop the
gripper returns to its home opening.

The ground station sends heartbeats twice a second. If the robot hears
nothing for `--link-timeout-s` (default 3 s), that is a stop: target
released, arm home, and a new **START** is needed once the link is back. Without a
window on the robot side, stop it with SIGTERM (`docker stop`, or `kill`):
the arm steps home, then the program quits. Ctrl-C quits without homing.

The transport layer is separate from the servo loop: `real/remote_link.py`
handles commands (UDP) and `real/video_stream.py` handles video (MJPEG over
HTTP, or raw frames for the HDMI output); `real/teleop.py` reads the leader arm
and turns its frames into follower commands. `tools/herelink_probe.py` measures a
link's command latency and loss on its own.

**AprilTag grid contact (`real.tag_servo`)**

Instead of red circles, the target is a flat board with two 14 mm tag36h11
tags and a grid of contact points around the reference tag. The size is the
outer edge of the black square, without the white margin
(`--tag-size-mm`). Every distance to the board scales with it, so measure it:
a wrong size puts the targets short of the board or past it. The tags give
the board's full 6D pose, so each point is touched **perpendicular** to the
surface. The second tag keeps the grid alive when the arm hides one tag.

```
python -m so101.apriltag_grid             # check: tags found, grid drawn, offset learned
python -m real.tag_servo [--spacing-mm 50] [--half 2] [--standoff 0.05]
                         [--contact-offset 0.005] [--max-angle-deg 15] [--dwell-s 1]
python -m real.tag_servo --remote udp:5005 --video-out raw:5600 --display none
python -m real.tag_servo --self-test      # offline: simulated arm, moving board
```

Quick start:

```
cd /home/teamc/VisualServoing_ArmIK
conda activate lerobot

# check the camera and grid (the arm doesn't move)
python -m so101.apriltag_grid

# arm, local window, first run stopping 2 cm short of the board
python -m real.tag_servo --contact-offset 0.02

# normal run (stops 5 mm from the surface)
python -m real.tag_servo

# with the ground station
python -m real.tag_servo --remote udp:5005 --stream-port 8080 --display none

# offline check, no hardware
python -m real.tag_servo --self-test
```

On the Jetson over Herelink (old gripper arm only -- on the rod arm use
`rod_servo`; Docker, from `~/arm`; see "Jetson + Herelink deployment" for the
network and `tools/hdmi_out.sh`):

```
docker compose run -d --name arm-servo --rm servo \
  python -m real.tag_servo --remote udp:5005 --video-out raw:5600 --display none --contact-offset 0.02
# then, on the laptop:
python -m real.ground_station --video rtsp://192.168.42.129:8554/fpv_stream --link udp:192.168.144.20:5005
```

Show both tags together for a second the first time: their offset is saved
to `calibration/tag_pair.json` (`--relearn` after moving a tag). Clicking grid
points, in the window or the ground station, queues them as targets `#1`,
`#2`, .... The arm takes them in order:

1. Transit to a pre-contact pose `--standoff` out along the normal.
2. Approach in a straight line along the normal to `--contact-offset` from the
   surface (0 touches it).
3. Dwell for `--dwell-s`.
4. Retreat back out the same line.

The contact pose is solved first, then the pre-contact pose. The gripper
axis goes as close to the inward normal as the 5-DOF arm allows. It is exact
in line with the arm and about 10° off for a point 5 cm to the side at 30 cm.
Targets out of reach, or more than `--max-angle-deg` off, are skipped at once,
with the reason printed and shown on the video for a few seconds. Planning
runs in a separate process (1–7 s on the Jetson), so the video keeps going
while the arm holds and waits for the plan.

The tag plane is the wall for `so101.wall_collision`, and the transit follows
the board when it moves. During the approach and contact the line is frozen:
if the board moves more than `--abort-m`, the arm backs out and tries again.
On the ground station a click queues a target too; **RELEASE** clears the
queue, **STOP** clears it and goes home, and **TELEOP** and the RC trigger work
as above. In the window, `u` removes
the last target and `c` clears all; the spacing, radius and grid size are set
with the window's trackbars.

**Troubleshooting (`tools/`)**

- `diagnose_shoulder_lift`: bounded lift stress test that logs load and
  current, to tell a real stall apart from a communication problem.
- `tune_shoulder_elbow_pid --p 24 --i 6`: try new gains on the two heavy
  joints. The change is temporary and resets on the next connect.

## 5. Jetson + Herelink deployment

The arm, its D435 and the Jetson ride on the drone; the operator's laptop is
on the ground. The Jetson runs `rod_servo` (the rod arm, `WRIST_ROD_NOTES.md`)
in Docker. Both the annotated video and the ground station's commands (UDP
5005) go over the Herelink's Ethernet link; the Jetson's display is not used, so
its desktop (gdm, AnyDesk) doesn't matter. The video is H.264 over UDP to the
ground station's port 5600 (`--h264-port`; 1280x720, up to 30 fps, 2.5 Mbit/s,
encoded by ffmpeg/libx264 -- the Orin Nano has no hardware H.264 encoder), sent
while the ground station is heard. MJPEG over HTTP (`--stream-port 8080`) stays
as a fallback, encoded only while someone watches it.

```
D435 -USB3- Jetson: rod_servo (Docker) --MJPEG :8080 / UDP 5005-- air unit Ethernet (5-pin to RJ45)
                    <- radio -> ground unit (Herelink controller) -USB tethering-> laptop: real.ground_station
```

That link carried about 17 Mbit/s Jetson -> laptop (UDP, 2026-11-02, short
range; 15 Mbit/s without loss). H.264: `--h264-width`, `--h264-fps`,
`--h264-kbps`. The receiver runs ~2 frames behind (on a laptop loopback 83 ms at
30 fps, 154 ms at 15), and a lost packet smears the picture until the next
keyframe (one a second). MJPEG: 640 px wide, JPEG quality 60, at most 15 fps,
~3 Mbit/s (`--stream-width`, `--stream-quality`, `--stream-fps`); 960 px / 70 /
26 fps took 11 Mbit/s and ~0.6 of a core.

The VIO stack has priority on the Jetson: the D456 (serial 333422300181) and
the FTDI cable to the flight controller (`/dev/ttyUSB0`, MAVROS) belong to VIO,
and the arm's code refuses both. The arm's D435 is pinned by serial in
`so101/camera_config.py` (`ARM_CAMERA_SERIAL` overrides it) and must run on
USB 3: plug it straight into a Jetson port with a USB 3 cable (check:
`tools.realsense_viewer --no-gui` says PASS; on USB 2 the camera fails with
"Couldn't resolve requests"). Its color exposure is the camera's auto exposure by
default; a fixed short one fights the drone's motion blur (e.g. 0.5 ms, gain 128); tune it on site with
`tools.realsense_viewer --exposure ... --gain ...` and pass the values as
`ARM_COLOR_EXPOSURE` / `ARM_COLOR_GAIN` (0.1 ms units; `auto` for auto exposure).

**Network (once per boot).** Herelink addresses: air unit 192.168.144.10,
ground unit 192.168.144.11 (and 192.168.42.129 towards the laptop).

```
# Jetson (Ethernet to the air unit)
sudo ip addr add 192.168.144.20/24 dev enP8p1s0
sudo ip route replace 192.168.42.0/24 via 192.168.144.11

# laptop: turn on USB tethering on the Herelink controller first, then
sudo ip route add 192.168.144.0/24 via 192.168.42.129
ping 192.168.144.20     # ~20 ms over the radio
```

The laptop's route is lost whenever tethering restarts (re-plugging the USB,
or the controller sleeping): turn tethering back on and add it again.

**Run.** On the Jetson, from `~/arm` (over SSH):

```
docker compose build servo                 # after every code change
docker compose run --rm servo python -m real.save_home_pose   # once per arm mount, see below
docker compose run -d --name arm-servo --rm servo
docker logs -f arm-servo                   # optional; a "perf:" line every 5 s
```

**The arm's view on the Herelink controller's screen (optional).** For QGC on
the controller, add `--video-out raw:5600` to the servo command and run
`systemd-run --user --unit=hdmi-out ~/arm/tools/hdmi_out.sh`. It shows the video
in a window on the Jetson's desktop, and the desktop goes out of the
DisplayPort into the air unit's HDMI 1, so the controller sees the whole
desktop with that window. gdm and AnyDesk keep running (don't stop gdm or use
`nvdrmvideosink`: direct DRM output fights GNOME for the display).

`servo` runs `real.rod_servo`: click a point of the target wall
(`calibration/wall_board.pdf`, four Tabloid sheets; ROD_ARM_GUIDE.md) in the ground
station and the rod holds 5 mm off it. With the leader arm on the laptop
(`--leader-port`), START then TELEOP makes the arm follow it: its wrist roll
turns B, its gripper handle tilts the rod (half open = straight); AUTO hands
back (hold, then home). No wall avoidance in teleop. The old gripper-arm
scripts (`visual_servo`, `tag_servo`) have no service: they would drive servo 6
as a gripper.

The service runs rod_servo under `real.arm_guard`: whatever stops it -- the
ground station link, STOP or the RC switch, `docker stop`, an error in its loop
(the camera gone), a plan that hangs -- the arm backs out of the wall and steps
home; when rod_servo itself crashes or hangs (no heartbeat for 10 s), the guard
kills it and brings the arm home itself. Only the motor bus gone (USB, power)
leaves the servos holding their last command.

**Home pose (rod arm, once per mount).** `calibration/home_pose.json` is per
setup and not in git. With the arm on its mount, turn it by hand (torque off)
to a pose clear of everything, wrist_roll near -90 deg (inside -95..+5), and
run `docker compose run --rm servo python -m real.save_home_pose`. It prints
the saved angles and flags any outside the URDF limits. Without a home marked
`"arm": "rod"`, rod_servo holds instead of going home (STOP, lost target, link
loss).

**Compute check next to VIO.** Each `perf:` line gives the loop rate, the mean
ms per stage (`wait` for the camera = slack; `tags`, `wall` are the main
CPU work) and how long the plans took, then `search %` (share of the image
searched for tags: a few windows around the tags nearest the target, 100 after
the board was lost) and `gray` (the image's mean brightness). Compare with VIO
running and stopped.
`tools/monitor_jetson.py` records the whole Jetson and plots it -- system CPU /
RAM / GPU, CPU cores and RAM per group (rod_servo main, its planner, ffmpeg,
the VIO container, desktop & remote, other), rod_servo's loop rate, and the
arm's START / STOP / TELEOP / target events:

```
# on the Jetson host (not in Docker), while the arm (and VIO) run
python3 tools/monitor_jetson.py record              # Ctrl-C to stop; --interval 5, --duration S
python3 tools/monitor_jetson.py plot logs/monitor-<date>-<time>   # -> monitor.png there
```

The arm steps to the home pose and waits for **START** from the ground station:

```
# laptop
python -m real.ground_station
# defaults: --video udp://0.0.0.0:5600 (H.264) --link udp:192.168.144.20:5005, and the
# leader arm (/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7A001385-if00) for TELEOP
# if it is plugged in (--leader-port none: without it)
# MJPEG instead: --video http://192.168.144.20:8080/stream.mjpg
```

**Stop.** **STOP** in the ground station sends the arm home and keeps it there.
To quit: `docker stop -t 60 arm-servo` (the arm steps home, then torque is
released). Don't use `docker kill`: it skips the step home.

**RC emergency stop (optional).** With `ARM_MAVLINK_URL` set to the arm's own
MAVLink endpoint, RC channel 8 (`--rc-channel`) is a master switch on top of
the ground station: while it reads low, or the flight controller goes silent,
the arm returns home and refuses targets; after it goes high again, the
ground station has to start again. The endpoint must not be the VIO FTDI
cable: give the arm its own Cube TELEM port, or forward MAVROS's link to a
local UDP port. Check it on its own with
`docker compose run --rm servo python -m real.mavlink_trigger`, then start
the servo with `ARM_MAVLINK_URL=... docker compose run ...`.


**Drone wall hover (`real.wall_hover`).** Fly the drone to the wall in Position
mode, the board in the arm camera's view, then click **HOVER** in the ground
station. rod_servo picks the board tag nearest the image centre as the
reference; `real.wall_hover` then switches PX4 to Offboard on its own and holds
the drone with two PID loops on the Jetson, sent to PX4 as position setpoints
(local NED, the yaw held as it was at the click):

- depth (forward / back): the camera's perpendicular distance to the wall plane
  fit to the D435 depth, brought slowly (`--approach-speed`, 0.03 m/s) to
  `--distance-m` (0.5 m);
- tag (left / right, up / down): the reference tag's centre, placed every frame
  by the whole board's pose (all visible tags, jump-filtered, laid onto the depth
  wall), held where it was in the camera at the click.

**HOVER OFF** (or the ground station's link dropping, or `docker stop`) hands
the drone back in Position mode. The pilot can take over at any time: switching
modes or moving the sticks (with `COM_RC_OVERRIDE` set for Offboard), after which
wall_hover stops commanding. It holds an axis whose measurement is missing,
leaves after 3 s without the tag, backs off below 0.25 m, backs off blind when
the depth vanishes up close (the D435 sees nothing nearer than ~0.2 m), and PX4's
own Offboard-loss failsafe covers wall_hover dying. Measurements that aren't finite
and plausible, a tag point off the depth wall, a short jump: held, never followed;
an axis without its measurement (or rod_servo silent) is held where the vehicle is
then. Setpoints stop (PX4's failsafe takes over) while PX4's position / attitude
isn't current, or wall_hover's loop stalls. Slow by default: at most 0.08 m per axis
ahead of the vehicle (~0.08 m/s), the setpoint never faster than 0.15 m/s. The arm is independent of
all this: START / targets / TELEOP work as before while the drone holds.

wall_hover needs its own MAVLink link to the Cube (`HOVER_MAVLINK_URL`; never the
VIO FTDI cable):

```
HOVER_MAVLINK_URL=/dev/ttyXXX docker compose run -d --name wall-hover --rm wall-hover
python -m real.wall_hover --self-test     # offline: simulated vehicle and camera
```

To show the control without letting it fly: `--dry-run` (PX4 is only read; the
pilot holds the drone in Position mode) with `--log logs`, then
`python -m real.plot_hover logs/hover-<time>.jsonl`: the camera's measured motion
against PX4's position (slope ~1 = vision, frames and signs right), the hold point
it places in NED (stays put while the drone moves), and the offset flown vs. that
predicted with wall_hover (the controller replayed on the log through an assumed PX4
position loop -- check `--px4-tau` against SITL). `--demo DIR`: a simulated flight.
Live, on the ground station: `python -m real.hover_viz` (wall_hover's `--viz-port`
5008 over Herelink) draws the offset by PX4 and by the camera, and the correction,
from behind and from above, with the last 10 s per axis; `--replay LOG` plays a log
in the same window (JETSON_RUN.md section 3).

PX4 parameters to check before flying it: `COM_OF_LOSS_T` (Offboard loss
timeout), `COM_OBL_RC_ACT` (0: Position), `COM_RC_OVERRIDE` (Offboard bit).
