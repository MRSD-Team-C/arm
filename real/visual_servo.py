"""Real-time visual servoing: keep the SO-101's tip on the selected red target
circle as it (or the arm) moves, using the camera->robot calibration from
calibrate_transform.py.

Target selection: every red circle in view gets a persistent ID drawn next to
it. The arm stays at home until you type an ID and press Enter in the video
window; then only that circle is tracked. Typing another ID switches targets
(the arm holds, re-fits the wall through the new circle and plans to it);
0 + Enter releases the target. If the selected circle disappears the arm
holds, and after --home-after-s returns home -- but the selection is kept:
if the circle reappears near its last position within --keep-target-s
(default 10 s) it keeps its ID and tracking resumes, otherwise the selection
is cleared.

With --single there is no selection: the largest red circle in view is
tracked as soon as it is confirmed, and kept while it stays in view; another
circle is picked only while it is hidden (see real.servo_target).

Loop: detect circles (camera frame) -> pick the target -> transform to robot base frame -> plan a
wall-safe joint path to it (so101.wall_collision) -> step the arm along that
path. If the circle is lost or no safe path is found, the arm holds its pose
instead of jumping anywhere; if that lasts --home-after-s (default 3 s), it
returns to the saved home pose and waits there -- along a wall-safe path when
there is a wall estimate, straight in joint space when there is none.

Wall avoidance: the target sits on a flat wall facing the camera, and the wall
may move. The wall plane is re-fit from the depth image every frame
(so101.wall_collision.WallTracker: acquired through the target on the first
detection, then tracked near its last position, with the arm's own points
masked out), and every motion is planned so that no link comes within
--clearance of it -- the IK has several arm configurations for the same tip
position, and a straight move between two of them can swing the elbow or
forearm through the wall. When the wall moves, the rest of the current path is
re-checked against it and replanned if no longer safe; if the wall comes into
the arm's clearance, the arm backs away along the wall normal. The tip is
aimed --standoff in front of the target, not onto it. Without a wall estimate
the arm does not track the target; the only motion is the return home.

Safety:
  --max-step-deg limits how far along the planned path the command advances
  per tick (default 2 deg/tick); all joints move together, so the arm stays on
  the collision-checked path. The command only advances while the arm keeps
  up with it (within --max-lag-deg).
  Start with the circle held still and check the arm settles smoothly before
  moving the circle around.

Controls (in the video window):
  digits      type a target ID (Backspace deletes)  [not with --single]
  Enter       track the typed ID; 0 + Enter releases the target  [not with --single]
  w           drop the wall estimate and re-acquire it on the next detection
  Esc         step straight back to the home pose (not wall-aware), then quit
              (torque released on disconnect; Ctrl-C quits without homing)
  SIGTERM     same as Esc (`docker stop`, `systemctl stop`)

Remote operation (robot computer without a screen, operator on another one):
  --remote takes commands from real.ground_station (real.remote_link). The arm
  waits at home until the ground station sends start; then a click (or an ID)
  picks the circle to follow, and stop releases it and returns home now, until
  the next start. If the ground station goes silent for --link-timeout-s, that
  is a stop too. The ground station can also switch to teleop (real.teleop):
  the arm releases the target and follows the operator's SO-101 leader arm,
  gripper included -- slowly at first (--max-step-deg) until it has caught up
  with the leader, then at up to --teleop-step-deg per tick. No wall
  avoidance in teleop: the operator steers clear by the video. If the leader
  frames stop the arm holds, and after --link-timeout-s that is a stop. Back
  in auto the arm holds, then returns home unless a target is picked. The
  annotated video goes out with --video-out raw:PORT (raw
  frames on localhost for tools/hdmi_out.sh, which shows them on the HDMI/DP
  output, e.g. into a Herelink air unit) and/or --stream-port (MJPEG over
  HTTP). --display none skips the local window; it is the default without a
  display.

Flight-controller trigger (--mavlink DEVICE, see real/mavlink_trigger.py): an
RC switch (or MAV_CMD_USER_1) on top of everything else -- while it reads
"stop", or the link to the flight controller drops, the arm returns home and
refuses targets; once it reads "start" again, the ground station must send
start again (without --remote, the trigger alone starts and stops the arm).
MAVLink is opt-in through ARM_MAVLINK_URL or --mavlink; the VIO
flight-controller cable is never used by this program.

    conda activate lerobot
    python -m real.visual_servo            # pick a target by ID
    python -m real.visual_servo --single   # auto-track the largest circle
    python -m real.visual_servo --remote udp:5005 --video-out raw:5600 --display none
"""

import argparse
import json
import os
import signal
import time

import cv2
import numpy as np

from so101.camera_config import DETECTOR_KWARGS, start_camera
from so101.ik import Chain
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101.red_circle_detector import CircleTracker, RedCircleDetector
from so101.wall_collision import (DEFAULT_RETREAT, ArmCollisionModel, WallTracker, arm_skeleton,
                                  densify, depth_to_points, plan_to_joints, plan_to_target)
from real.home_pose import load_home, move_to_home
from real.mavlink_trigger import FC_PORT, add_trigger_args, trigger_from_args
from real.remote_link import open_command_link
from real.servo_target import LargestSelector, ManualSelector, TargetFilter, visible_ids
from real.teleop import GRIP_CAP, GRIP_STEP, TeleopFollower
from real.video_stream import MjpegServer, RawFrameServer

# The arm's motor bus by its USB serial number, so it can't swap with another
# USB serial device; plain /dev/ttyACM0 where that board isn't plugged in.
ARM_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7A000362-if00"
PORT = ARM_PORT if os.path.exists(ARM_PORT) else "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"
CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
CALIB_PATH = os.path.join(CALIB_DIR, "camera_robot_calibration.json")

# shoulder_lift/elbow_flex stalled short of target under the default gains
# (P=16, I=0 -- no integral term to cancel gravity droop), and the defaults made
# the tip shake near the target after long moves even more than P=30, I=6, D=32
# did. Tuned per joint on the real arm (the two carry different loads).
HEAVY_JOINTS_PID = {"shoulder_lift": (25, 15, 32), "elbow_flex": (20, 15, 32)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-step-deg", type=float, default=1.0,
                   help="max per-motor joint change per control tick along the planned path")
    p.add_argument("--teleop-step-deg", type=float, default=4.0,
                   help="teleop: max per-joint change per control tick while following the leader arm "
                        "(--max-step-deg until it has caught up with it)")
    p.add_argument("--max-lag-deg", type=float, default=10.0,
                   help="pause advancing along the path while any joint is further than "
                        "this behind the last command")
    p.add_argument("--clearance", type=float, default=0.03,
                   help="min distance (m) between the arm body and the wall; the last "
                        "5 cm of the gripper only needs --standoff / 2")
    p.add_argument("--standoff", type=float, default=0.01,
                   help="aim the tip this far (m) in front of the target, along the wall normal; "
                        "the arm backs off if the wall comes within half of it")
    p.add_argument("--replan-m", type=float, default=0.01,
                   help="replan mid-path when the target has moved more than this (m)")
    p.add_argument("--smoothing", type=float, default=0.3,
                   help="EMA weight on new target vs. previous (0-1, lower = smoother/slower)")
    p.add_argument("--max-jump-m", type=float, default=0.08,
                   help="ignore a new detection if it jumps more than this far from the "
                        "last accepted target (rejects spurious detections)")
    p.add_argument("--jump-accept-frames", type=int, default=5,
                   help="accept a jumped target anyway after this many consecutive rejections "
                        "(the target really moved, not a one-frame depth glitch)")
    p.add_argument("--home-after-s", type=float, default=3.0,
                   help="return to the home pose after this long without a tracked target "
                        "(target lost or IK not converging)")
    p.add_argument("--keep-target-s", type=float, default=10.0,
                   help="keep the selected circle's ID this long after it was last seen; if it "
                        "reappears near its last position in time, tracking resumes without "
                        "re-entering the ID (never shorter than --home-after-s)")
    p.add_argument("--single", action="store_true",
                   help="track only the largest red circle, automatically -- no IDs, no selection")
    p.add_argument("--remote", metavar="SPEC", default=None,
                   help="take target selection commands from real.ground_station over this link, "
                        "e.g. udp:5005 (listen on UDP port 5005)")
    p.add_argument("--link-timeout-s", type=float, default=3.0,
                   help="with --remote: stop (release the target, return home) when the ground "
                        "station has been silent this long (it sends heartbeats twice a second)")
    p.add_argument("--stream-port", type=int, default=None,
                   help="serve the annotated video as MJPEG at http://<this-host>:PORT/stream.mjpg")
    p.add_argument("--video-out", metavar="raw:PORT", default=None,
                   help="send the annotated video as raw BGRx frames to localhost:PORT, for "
                        "tools/hdmi_out.sh (HDMI/DP output without a desktop)")
    p.add_argument("--display", choices=("window", "none"),
                   default="window" if os.environ.get("DISPLAY") else "none",
                   help="none: no local video window (and no keyboard; stop with SIGTERM or the "
                        "ground station); the default without a display")
    p.add_argument("--headless", dest="display", action="store_const", const="none",
                   help="same as --display none")
    p.add_argument("--port", default=PORT, help="serial port of the arm's motor bus")
    p.add_argument("--mavlink", metavar="DEVICE", default=FC_PORT or None,
                   help="only servo while the flight controller on this MAVLink connection "
                        "allows it (serial device or pymavlink URL); set ARM_MAVLINK_URL for a "
                        "default; the VIO FTDI cable is rejected")
    add_trigger_args(p)
    args = p.parse_args()
    if args.remote and args.single:
        p.error("--remote picks the target from the ground station; it can't be combined with --single")
    raw_port = None
    if args.video_out:
        kind, _, port = args.video_out.partition(":")
        if kind != "raw" or not port.isdigit():
            p.error(f"--video-out {args.video_out!r}: expected raw:PORT")
        raw_port = int(port)

    with open(CALIB_PATH) as f:
        calib = json.load(f)
    R, t = np.array(calib["R"]), np.array(calib["t"])

    # Open the ports before touching the hardware, so a port in use fails early.
    link = open_command_link(args.remote, args.link_timeout_s) if args.remote else None
    streamer = MjpegServer(args.stream_port) if args.stream_port else None
    raw_out = RawFrameServer(raw_port) if raw_port else None
    if link is not None:
        print(f"remote: waiting for the ground station on {args.remote}")
    if streamer is not None:
        print(f"video: http://<this-host>:{streamer.port}/stream.mjpg")
    if raw_out is not None:
        print(f"video: raw BGRx frames on 127.0.0.1:{raw_out.port} (tools/hdmi_out.sh)")
    trigger = trigger_from_args(args.mavlink, args) if args.mavlink else None

    chain = Chain()

    robot = SO101Follower(SO101FollowerConfig(
        port=args.port,
        id=ROBOT_ID,
        # Hard guard only: the path (teleop) already limits each tick to max_step_deg
        # (teleop_step_deg), but the driver clips relative to the *measured* position,
        # and a joint sagging a degree or two under gravity would get clipped short and
        # bend the arm off the checked path. Leave room for the lag the path executor
        # tolerates. The gripper goes with every command (the driver wants the same
        # joints every time), with a cap of its own.
        max_relative_target=dict.fromkeys(
            chain.names, max(args.max_step_deg, args.teleop_step_deg) + args.max_lag_deg) | {"gripper": GRIP_CAP},
    ))
    robot.connect()
    with robot.bus.torque_disabled():
        for motor, (kp, ki, kd) in HEAVY_JOINTS_PID.items():
            robot.bus.write("P_Coefficient", motor, kp)
            robot.bus.write("I_Coefficient", motor, ki)
            robot.bus.write("D_Coefficient", motor, kd)

    home = load_home()
    move_to_home(robot, home=home, step_deg=args.max_step_deg)
    q_home = np.radians([home[f"{name}.pos"] for name in chain.names]) if home else None
    grip_home = home.get("gripper.pos") if home else None

    pipeline, align, intr, depth_scale = start_camera()

    detector = RedCircleDetector(**DETECTOR_KWARGS)
    # IDs outlive a short occlusion for as long as the arm holds before homing.
    circles = CircleTracker(gate_px=detector.consistency_px, confirm_frames=detector.consistency_frames,
                            max_age_s=max(args.keep_target_s, args.home_after_s))
    selector = LargestSelector() if args.single else ManualSelector(remote=link is not None)

    obs = robot.get_observation()
    q = np.radians([obs[f"{name}.pos"] for name in chain.names])
    q_sent = q_home if q_home is not None else q  # last arm command (move_to_home's)
    grip_cmd = float(obs["gripper.pos"])
    target = TargetFilter(args.smoothing, args.max_jump_m, args.jump_accept_frames,
                          initial=chain.fk(q)[:3, 3])
    last_tracked = time.time()  # last time a wall-safe path was following the target
    at_home = True  # already at home: don't re-home until tracking resumes
    tracker = WallTracker(R, t)
    model = None  # ArmCollisionModel for tracker.wall, None while there is no wall estimate
    # Path being executed: dict(path=[q, ...] densified, i=next index to send,
    # purpose="target" | "home" | "escape", goal=tip target (None when homing),
    # q_goal=final joints, kind=str).
    plan = None
    step = np.radians(args.max_step_deg)
    rng = np.random.default_rng(0)

    def new_plan(p, purpose, goal):
        return dict(path=densify(p["waypoints"], step), i=1, purpose=purpose, goal=goal,
                    q_goal=p["q_goal"], kind=p["kind"])

    def send(q_arm, grip):
        nonlocal q_sent
        q_sent = q_arm
        robot.send_action({f"{name}.pos": float(np.degrees(v)) for name, v in zip(chain.names, q_arm)}
                          | {"gripper.pos": float(grip)})

    # mode "teleop" (ground station only): the leader arm drives the arm instead of the target
    mode = "auto"
    teleop = TeleopFollower(np.degrees(chain.lower), np.degrees(chain.upper), args.teleop_step_deg,
                            args.max_step_deg, args.max_lag_deg) if link is not None else None

    # The arm may follow a target only while `started` (by the ground station's
    # start; always without --remote) and `rc_ok` (the flight controller's
    # trigger allows it; always without --mavlink). A stop from either side --
    # or the ground link or the flight-controller link dropping -- releases the
    # target and sends the arm home now.
    started = link is None
    rc_ok, rc_why = trigger is None, "no trigger"
    stop = []  # set by Esc / SIGTERM: home, then quit
    signal.signal(signal.SIGTERM, lambda *_: stop.append("SIGTERM"))
    if link is not None:
        print("At home. Waiting for start from the ground station.")
    elif trigger is not None:
        print(f"At home. Waiting for a start request on {args.mavlink}.")
    else:
        print("Tracking. Hold the circle still first and check the arm settles smoothly.")
    fps, t_prev = 0.0, time.time()
    key = 0xFF  # key pressed during the previous frame (0xFF: none); the selector acts on it
    link_was_ok = False  # the ground station was heard within --link-timeout-s last frame
    home_requested = False  # a stop: go home now instead of after --home-after-s
    t_status = 0.0
    try:
        while not stop:
            frames = align.process(pipeline.wait_for_frames(5000))
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale

            dets, _ = detector.detect_all(color, depth_m, intr)
            now = time.time()
            tracks = circles.update(dets, now)

            # --- start / stop: ground station commands, ground link, flight-controller trigger
            changed = False

            def stop_arm(why):
                nonlocal started, home_requested, changed, mode
                print(f"{why} -- releasing the target and returning home")
                changed = selector.release() or changed
                started = link is None
                home_requested = True
                mode = "auto"

            cmds = link.poll() if link is not None else []
            results, to_selector = {}, []
            for cmd in cmds:
                if cmd.op == "start":
                    if not rc_ok:
                        results[cmd.seq] = "rc stop"
                        print(f"remote: start refused -- the flight controller says stop ({rc_why})")
                    else:
                        if not started:
                            print("remote: START -- pick a target")
                        started = True
                elif cmd.op in ("stop", "home"):
                    stop_arm("remote: STOP")
                elif cmd.op == "reset_wall":
                    print("remote: dropping the wall estimate -- re-acquiring on the next detection")
                    tracker.reset()
                elif (cmd.op in ("select_at", "select_id") or cmd.mode == "teleop") and not (started and rc_ok):
                    results[cmd.seq] = "not started" if rc_ok else "rc stop"
                elif cmd.op in ("select_at", "select_id") and mode == "teleop":
                    results[cmd.seq] = "teleop mode"
                elif cmd.op == "mode" and cmd.mode == "teleop" and mode != "teleop":
                    frame = link.leader()
                    if frame is None or now - frame.t > args.link_timeout_s:
                        results[cmd.seq] = "no leader arm data"
                        print("remote: teleop refused -- no leader arm frames from the ground station")
                    else:
                        print("remote: TELEOP -- following the leader arm (slowly until caught up)")
                        mode = "teleop"
                        changed = selector.release() or changed
                        plan, at_home = None, False
                        teleop.engage(np.append(np.degrees(q_sent), grip_cmd))
                elif cmd.op == "mode" and cmd.mode == "auto" and mode == "teleop":
                    print(f"remote: AUTO -- holding; home in {args.home_after_s:.0f} s unless a target is picked")
                    mode = "auto"
                    last_tracked = time.time()
                elif cmd.op != "mode":  # a mode we are already in: nothing to do
                    to_selector.append(cmd)
            changed = selector.update(tracks, key if started and rc_ok else 0xFF, now,
                                      commands=to_selector,
                                      frame_size=(color.shape[1], color.shape[0])) or changed
            link_ok = link is not None and link.link_ok(now)
            if link_was_ok and not link_ok:
                stop_arm(f"LINK LOST: no word from the ground station for {args.link_timeout_s:.0f} s")
            elif link_ok and not link_was_ok:
                print("remote: ground station connected")
            link_was_ok = link_ok
            if trigger is not None:
                requested, rc_why = trigger.poll()
                if requested != rc_ok:
                    rc_ok = requested
                    if rc_ok:
                        print(f"flight controller: start allowed ({rc_why})"
                              + (" -- waiting for start from the ground station" if link else ""))
                    else:
                        stop_arm(f"flight controller: STOP ({rc_why})")
            for cmd in cmds:
                link.ack(cmd.seq, results.get(cmd.seq, selector.results.get(cmd.seq, "ok")))
            if changed:
                # Switched, released or expired: hold, and plan to the new target from here.
                target.reset()
                if plan is not None and plan["purpose"] == "target":
                    plan = None
                if selector.track is not None:
                    # The new circle may be on another surface: re-fit the wall through it.
                    print(f"target #{selector.track.id} -- re-acquiring the wall through it")
                    tracker.reset()
            trk = selector.track
            # Stopped: ignore the target, which also drops a path to it (--single re-picks one).
            seen = trk is not None and trk.visible and trk.det.xyz_m is not None and started and rc_ok
            det = trk.det if seen else None

            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            # Always plan from where the arm actually is, not from the last command --
            # if the real motion can't keep up with the target (rate limit, gravity, an
            # obstruction), assuming we already got there makes each new plan drift
            # further from reality, and the collision check would be of the wrong path.
            obs = robot.get_observation()
            q = np.radians([obs[f"{name}.pos"] for name in chain.names])

            # --- wall: re-fit every frame; re-check the running path when it moves
            wall = tracker.update(depth_to_points(depth_m, intr), det.xyz_m if seen else None,
                                  arm_skeleton(chain, q)[0])
            if wall is None:
                if model is not None:
                    print("lost the wall -- not tracking until the target re-acquires it")
                model = None
                if plan is not None and plan["purpose"] != "home":
                    plan = None  # a path home is followed with or without a wall
            elif model is None or model.wall is not wall:
                if model is None:
                    print(f"wall acquired: {wall}")
                model = ArmCollisionModel(chain, wall, clearance=args.clearance,
                                          tip_clearance=args.standoff / 2)
                if plan is not None and not model.check_path([q] + plan["path"][plan["i"]:]):
                    print(f"wall moved ({wall}) -- current path no longer safe, replanning")
                    plan = None

            # --- target
            if seen:
                if target.update(R @ np.array(det.xyz_m) + t) and model is not None:
                    goal = wall.project(target.position) + args.standoff * wall.n
                    tracking = plan is not None and plan["purpose"] == "target"
                    done = tracking and plan["i"] >= len(plan["path"])
                    moved = np.linalg.norm(goal - plan["goal"]) if tracking else np.inf
                    if moved > (0.003 if done else args.replan_m):
                        new = plan_to_target(chain, model, q, goal, q_home=q_home,
                                             q_prev_goal=plan["q_goal"] if tracking else None,
                                             rng=rng)
                        if new is None:
                            print(f"no wall-safe path to {goal.round(3)} -- "
                                  + ("finishing the previous path" if tracking else "holding"))
                        else:
                            plan = new_plan(new, "target", goal)
                            if new["kind"] != "direct":
                                print(f"planned {new['kind']} path ({len(plan['path'])} steps) "
                                      "to avoid the wall")
                            last_tracked, at_home = time.time(), False
                    elif tracking:
                        last_tracked, at_home = time.time(), False
                    tip = chain.fk(q)[:3, 3]
                    print(f"target={goal.round(3)}  tip={tip.round(3)}  "
                          f"wall dist={wall.distance(tip):+.3f}")
            else:
                # Target lost: the tracker re-confirms it over several frames when it
                # comes back, so take its new position directly instead of gating it
                # against a stale one (which would reject it forever if it moved).
                target.reset()
                if plan is not None and plan["purpose"] == "target":
                    plan = None  # hold where we are; replan from here when it comes back

            # --- teleop: the leader arm drives every joint, gripper included
            sent = False
            if mode == "teleop":
                frame = link.leader()
                if frame is None or now - frame.t > args.link_timeout_s:
                    stop_arm(f"TELEOP: no leader arm frames for {args.link_timeout_s:.0f} s")
                else:
                    cmd6 = teleop.update(np.degrees(q), frame.q, now - frame.t)
                    grip_cmd = cmd6[-1]
                    send(np.radians(cmd6[:-1]), grip_cmd)
                    sent = True

            # --- the wall came into the arm's clearance and nothing is moving it out
            # (no path, or the current one already finished): back off along the normal
            # (not in teleop: the operator steers)
            idle = plan is None or plan["i"] >= len(plan["path"])
            if model is not None and idle and mode != "teleop" and model.violation(q) > 0:
                tip = chain.fk(q)[:3, 3]
                new = plan_to_target(chain, model, q, tip + DEFAULT_RETREAT * wall.n, rng=rng)
                if new is None:
                    print("WARNING: arm is within the wall clearance and no way back was found")
                else:
                    print("the wall moved into the arm's clearance -- backing away")
                    plan = new_plan(new, "escape", tip + DEFAULT_RETREAT * wall.n)

            if (not at_home and mode != "teleop" and (plan is None or plan["purpose"] != "home")
                    and (home_requested or time.time() - last_tracked > args.home_after_s)):
                if not home_requested:
                    print(f"no tracked target for {args.home_after_s:.0f} s -- returning to home pose")
                if selector.track is not None:
                    print(f"still waiting for target #{selector.track.id} (kept for "
                          f"{circles.max_age_s:.0f} s after it was last seen)")
                if q_home is None:
                    new = None
                elif model is not None:
                    new = plan_to_joints(chain, model, q, q_home)
                else:  # no wall estimate: straight joint-space move, not wall-aware
                    new = dict(waypoints=[q, q_home], kind="direct (no wall)", q_goal=q_home)
                if new is None:
                    print("no home pose saved" if q_home is None
                          else "no wall-safe path home -- holding")
                    last_tracked = time.time()  # retry after another home_after_s
                else:
                    plan = new_plan(new, "home", None)
                    target.reset()
            home_requested = False  # acted on above, or already home / on the way

            # --- outside teleop the gripper goes back to its home opening, at teleop's rate
            grip_was = grip_cmd
            if mode != "teleop" and grip_home is not None:
                grip_cmd += float(np.clip(grip_home - grip_cmd, -GRIP_STEP, GRIP_STEP))

            # --- step along the planned path, all joints together. Wait (resend the last
            # command) while the arm lags behind, so it can't fall off the checked path,
            # and don't send anything while this frame's wall fit failed (stale wall) --
            # except on the way home, which goes ahead with or without a wall.
            if plan is not None and (tracker.misses == 0 or plan["purpose"] == "home"):
                i = plan["i"]
                if i < len(plan["path"]) and np.max(np.abs(q - plan["path"][i - 1])) <= np.radians(args.max_lag_deg):
                    plan["i"] = i = i + 1
                send(plan["path"][min(i, len(plan["path"])) - 1], grip_cmd)
                sent = True
                if plan["purpose"] == "home" and plan["i"] >= len(plan["path"]):
                    print("at home pose")
                    plan, at_home = None, True
            if not sent and grip_cmd != grip_was:
                send(q_sent, grip_cmd)  # the arm holds its last command

            selector.draw(color, tracks, fps)
            cv2.putText(color, f"tracking target: {target.position.round(3)}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            status = "wall: none (needs the target to acquire)" if wall is None else (
                f"wall n={wall.n.round(2)} d={-wall.distance(np.zeros(3)):.3f}  "
                f"path: {plan['purpose'] + '/' + plan['kind'] if plan else 'hold'}")
            cv2.putText(color, status, (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            if link is not None:
                cv2.putText(color, "link: ok" if link_ok
                            else "link: LOST" if link.last_heard is not None
                            else "link: waiting for the ground station", (10, 135),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if link_ok else (0, 0, 255),
                            2, cv2.LINE_AA)
            if link is not None or trigger is not None:
                arm, arm_color = (("ARM: RC STOP" + (f" ({rc_why})" if rc_why else ""), (0, 0, 255)) if not rc_ok
                                  else (f"ARM: TELEOP -- {teleop.state} (max err {teleop.err:.0f} deg)",
                                        (255, 255, 0)) if mode == "teleop"
                                  else ("ARM: STARTED -- click a circle to follow it" if link else "ARM: STARTED",
                                        (0, 255, 0)) if started
                                  else ("ARM: STOPPED -- press s on the ground station to start", (0, 165, 255)))
                cv2.putText(color, arm, (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, arm_color, 2, cv2.LINE_AA)
            if link is not None and (cmds or now - t_status >= 0.5):  # acks right away, else at 2 Hz
                t_status = now
                link.send_status(dict(
                    selected=selector.track.id if selector.track is not None else None,
                    target_visible=seen, visible=visible_ids(tracks),
                    plan=plan["purpose"] if plan else "hold", wall=wall is not None,
                    started=started, rc="off" if trigger is None else "ok" if rc_ok else "stop",
                    mode=mode, teleop=teleop.state if mode == "teleop" else None))
            if streamer is not None:
                streamer.publish(color)
            if raw_out is not None:
                raw_out.publish(color)
            if args.display == "window":
                cv2.imshow("Visual servo", color)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # Esc
                    stop.append("Esc")
                if key == ord("w"):
                    print("dropping the wall estimate -- re-acquiring on the next detection")
                    tracker.reset()

        # Esc / SIGTERM: step straight back to the saved home pose (not wall-aware), then quit.
        print(f"{stop[0]} -- returning to the home pose")
        move_to_home(robot, home=home, step_deg=args.max_step_deg)
    finally:
        pipeline.stop()
        if args.display == "window":
            cv2.destroyAllWindows()
        if trigger is not None:
            trigger.close()
        robot.disconnect()
        for out in (link, streamer, raw_out):
            if out is not None:
                out.close()

if __name__ == "__main__":
    main()
