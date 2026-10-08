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

Remote operation (robot computer without a screen, operator on another one):
  --stream-port serves the annotated video as MJPEG (real.video_stream), and
  --remote takes commands from real.ground_station (real.remote_link): click a
  circle to follow it, release, return home, re-acquire the wall. The loop
  itself is unchanged; only the selection input differs. If the ground station
  goes silent for --link-timeout-s, the target is released (hold, then home).
  --display none skips the local window (then Ctrl-C quits, without homing).

    conda activate lerobot
    python -m real.visual_servo            # pick a target by ID
    python -m real.visual_servo --single   # auto-track the largest circle
    python -m real.visual_servo --remote udp:5005 --stream-port 8080 --display none
"""

import argparse
import json
import os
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
from real.remote_link import open_command_link
from real.servo_target import LargestSelector, ManualSelector, TargetFilter, visible_ids
from real.video_stream import MjpegServer

PORT = "/dev/ttyACM0"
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
                   help="with --remote: release the target when the ground station has been silent "
                        "this long (it sends heartbeats twice a second)")
    p.add_argument("--stream-port", type=int, default=None,
                   help="serve the annotated video as MJPEG at http://<this-host>:PORT/stream.mjpg")
    p.add_argument("--display", choices=("window", "none"), default="window",
                   help="none: no local video window (and no keyboard; Ctrl-C quits without homing)")
    args = p.parse_args()
    if args.remote and args.single:
        p.error("--remote picks the target from the ground station; it can't be combined with --single")

    with open(CALIB_PATH) as f:
        calib = json.load(f)
    R, t = np.array(calib["R"]), np.array(calib["t"])

    # Open the ports before touching the hardware, so a port in use fails early.
    link = open_command_link(args.remote, args.link_timeout_s) if args.remote else None
    streamer = MjpegServer(args.stream_port) if args.stream_port else None
    if link is not None:
        print(f"remote: waiting for the ground station on {args.remote}")
    if streamer is not None:
        print(f"video: http://<this-host>:{streamer.port}/stream.mjpg")

    chain = Chain()

    robot = SO101Follower(SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        # Hard guard only: the path already limits each tick to max_step_deg, but the
        # driver clips relative to the *measured* position, and a joint sagging a
        # degree or two under gravity would get clipped short and bend the arm off
        # the checked path. Leave room for the lag the path executor tolerates.
        max_relative_target=dict.fromkeys(chain.names, args.max_step_deg + args.max_lag_deg),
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

    pipeline, align, intr, depth_scale = start_camera()

    detector = RedCircleDetector(**DETECTOR_KWARGS)
    # IDs outlive a short occlusion for as long as the arm holds before homing.
    circles = CircleTracker(gate_px=detector.consistency_px, confirm_frames=detector.consistency_frames,
                            max_age_s=max(args.keep_target_s, args.home_after_s))
    selector = LargestSelector() if args.single else ManualSelector(remote=link is not None)

    obs = robot.get_observation()
    q = np.radians([obs[f"{name}.pos"] for name in chain.names])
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

    print("Tracking. Hold the circle still first and check the arm settles smoothly.")
    fps, t_prev = 0.0, time.time()
    key = 0xFF  # key pressed during the previous frame (0xFF: none); the selector acts on it
    link_was_ok = False  # the ground station was heard within --link-timeout-s last frame
    home_requested = False  # remote "home": go home now instead of after --home-after-s
    t_status = 0.0
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames(5000))
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale

            dets, _ = detector.detect_all(color, depth_m, intr)
            now = time.time()
            tracks = circles.update(dets, now)
            cmds = link.poll() if link is not None else []
            changed = selector.update(tracks, key, now, commands=cmds,
                                      frame_size=(color.shape[1], color.shape[0]))
            link_ok = link is not None and link.link_ok(now)
            if link_was_ok and not link_ok:
                print(f"LINK LOST: no word from the ground station for {args.link_timeout_s:.0f} s "
                      "-- releasing the target")
                changed = selector.release() or changed
            elif link_ok and not link_was_ok:
                print("remote: ground station connected")
            link_was_ok = link_ok
            for cmd in cmds:
                if cmd.op == "reset_wall":
                    print("remote: dropping the wall estimate -- re-acquiring on the next detection")
                    tracker.reset()
                elif cmd.op == "home":  # the selector already released the target
                    print("remote: return home")
                    home_requested = True
                link.ack(cmd.seq, selector.results.get(cmd.seq, "ok"))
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
            seen = trk is not None and trk.visible and trk.det.xyz_m is not None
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

            # --- the wall came into the arm's clearance and nothing is moving it out
            # (no path, or the current one already finished): back off along the normal
            idle = plan is None or plan["i"] >= len(plan["path"])
            if model is not None and idle and model.violation(q) > 0:
                tip = chain.fk(q)[:3, 3]
                new = plan_to_target(chain, model, q, tip + DEFAULT_RETREAT * wall.n, rng=rng)
                if new is None:
                    print("WARNING: arm is within the wall clearance and no way back was found")
                else:
                    print("the wall moved into the arm's clearance -- backing away")
                    plan = new_plan(new, "escape", tip + DEFAULT_RETREAT * wall.n)

            if (not at_home and (plan is None or plan["purpose"] != "home")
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

            # --- step along the planned path, all joints together. Wait (resend the last
            # command) while the arm lags behind, so it can't fall off the checked path,
            # and don't send anything while this frame's wall fit failed (stale wall) --
            # except on the way home, which goes ahead with or without a wall.
            if plan is not None and (tracker.misses == 0 or plan["purpose"] == "home"):
                i = plan["i"]
                if i < len(plan["path"]) and np.max(np.abs(q - plan["path"][i - 1])) <= np.radians(args.max_lag_deg):
                    plan["i"] = i = i + 1
                q_cmd = plan["path"][min(i, len(plan["path"])) - 1]
                robot.send_action({f"{name}.pos": float(np.degrees(v)) for name, v in zip(chain.names, q_cmd)})
                if plan["purpose"] == "home" and plan["i"] >= len(plan["path"]):
                    print("at home pose")
                    plan, at_home = None, True

            selector.draw(color, tracks, fps)
            cv2.putText(color, f"tracking target: {target.position.round(3)}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            status = "wall: none (needs the target to acquire)" if wall is None else (
                f"wall n={wall.n.round(2)} d={-wall.distance(np.zeros(3)):.3f}  "
                f"path: {plan['purpose'] + '/' + plan['kind'] if plan else 'hold'}")
            cv2.putText(color, status, (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            if link is not None:
                cv2.putText(color, "link: ok -- click a circle in the ground station" if link_ok
                            else "link: LOST" if link.last_heard is not None
                            else "link: waiting for the ground station", (10, 135),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if link_ok else (0, 0, 255),
                            2, cv2.LINE_AA)
                # Right away after commands (their acks), else twice a second.
                if cmds or now - t_status >= 0.5:
                    t_status = now
                    link.send_status(dict(
                        selected=selector.track.id if selector.track is not None else None,
                        target_visible=seen, visible=visible_ids(tracks),
                        plan=plan["purpose"] if plan else "hold", wall=wall is not None))
            if streamer is not None:
                streamer.publish(color)
            if args.display == "window":
                cv2.imshow("Visual servo", color)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # Esc
                    break
                if key == ord("w"):
                    print("dropping the wall estimate -- re-acquiring on the next detection")
                    tracker.reset()

        # Esc: step straight back to the saved home pose (not wall-aware), then quit.
        print("Esc -- returning to the home pose")
        move_to_home(robot, home=home, step_deg=args.max_step_deg)
    finally:
        pipeline.stop()
        if args.display == "window":
            cv2.destroyAllWindows()
        robot.disconnect()
        if link is not None:
            link.close()
        if streamer is not None:
            streamer.close()


if __name__ == "__main__":
    main()
