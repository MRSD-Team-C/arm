"""Real-time visual servoing: keep the SO-101's tip on the red target circle
as it (or the arm) moves, using the camera->robot calibration from
calibrate_transform.py.

Loop: detect circle (camera frame) -> transform to robot base frame -> IK,
warm-started from the previous solution -> send to the arm. If the circle
is lost or IK doesn't converge, the arm holds its last commanded pose
instead of jumping anywhere; if that lasts --home-after-s (default 3 s), it
returns to the saved home pose and waits there for the target.

Safety:
  --max-step-deg limits per-tick joint motion (default 2 deg/tick), so a bad
  detection can only nudge the arm a little before the next frame corrects it.
  Start with the circle held still and check the arm settles smoothly before
  moving the circle around.

Controls:
  q / Esc     quit (torque released on disconnect)

    conda activate lerobot
    python -m real.visual_servo
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

from so101.camera_config import DETECTOR_KWARGS, start_camera
from so101.ik import Chain, ik
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101.red_circle_detector import RedCircleDetector, draw
from real.home_pose import move_to_home

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"
CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
CALIB_PATH = os.path.join(CALIB_DIR, "camera_robot_calibration.json")

# shoulder_lift/elbow_flex stalled short of target under the default gains
# (P=16, I=0 -- no integral term to cancel gravity droop). Verified with
# tune_shoulder_elbow_pid.py that P=30, I=6 tracks smoothly with no oscillation.
HEAVY_JOINTS_PID = {"shoulder_lift": (30, 6, 32), "elbow_flex": (30, 6, 32)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-step-deg", type=float, default=2.0,
                   help="max per-motor joint change per control tick, for safety")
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
    args = p.parse_args()

    with open(CALIB_PATH) as f:
        calib = json.load(f)
    R, t = np.array(calib["R"]), np.array(calib["t"])

    chain = Chain()

    robot = SO101Follower(SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        max_relative_target=dict.fromkeys(chain.names, args.max_step_deg),
    ))
    robot.connect()
    with robot.bus.torque_disabled():
        for motor, (kp, ki, kd) in HEAVY_JOINTS_PID.items():
            robot.bus.write("P_Coefficient", motor, kp)
            robot.bus.write("I_Coefficient", motor, ki)
            robot.bus.write("D_Coefficient", motor, kd)

    move_to_home(robot, step_deg=args.max_step_deg)

    pipeline, align, intr, depth_scale = start_camera()

    detector = RedCircleDetector(**DETECTOR_KWARGS)

    obs = robot.get_observation()
    q = np.radians([obs[f"{name}.pos"] for name in chain.names])
    smoothed_target = chain.fk(q)[:3, 3].copy()
    have_target = False
    rejected = 0  # consecutive frames rejected by the jump gate
    last_tracked = time.time()  # last time a converged IK solution was sent
    at_home = True  # already at home: don't re-home until tracking resumes

    print("Tracking. Hold the circle still first and check the arm settles smoothly.")
    fps, t_prev = 0.0, time.time()
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames(5000))
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale

            det, _ = detector.detect(color, depth_m, intr)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            # Always warm-start from where the arm actually is, not from the last IK
            # solution -- if the real motion can't keep up with the target (rate
            # limit, gravity, an obstruction), assuming we already got there makes
            # each new solve drift further from reality instead of correcting.
            obs = robot.get_observation()
            q = np.radians([obs[f"{name}.pos"] for name in chain.names])

            if det is not None and det.confirmed and det.xyz_m is not None:
                raw_target = R @ np.array(det.xyz_m) + t
                jump = np.linalg.norm(raw_target - smoothed_target) if have_target else 0.0
                if jump > args.max_jump_m:
                    rejected += 1
                    if rejected >= args.jump_accept_frames:
                        # Persistently far away: the target really moved, re-seed on it.
                        print(f"detection jumped {jump:.3f} m for {rejected} frames -- accepting new target")
                        have_target = False
                if not have_target or jump <= args.max_jump_m:
                    smoothed_target = (
                        args.smoothing * raw_target + (1 - args.smoothing) * smoothed_target
                        if have_target else raw_target
                    )
                    have_target = True
                    rejected = 0

                    q_target, converged, error = ik(chain, smoothed_target, q0=q, restarts=1)
                    tip = chain.fk(q)[:3, 3]
                    print(f"target={smoothed_target.round(3)}  tip={tip.round(3)}  converged={converged}")
                    if converged:
                        action = {f"{name}.pos": float(np.degrees(v)) for name, v in zip(chain.names, q_target)}
                        robot.send_action(action)
                        last_tracked, at_home = time.time(), False
                    else:
                        print(f"IK did not converge (error={error:.3f} m) -- holding position")
                else:
                    print(f"detection jumped {jump:.3f} m -- ignoring as spurious")
            else:
                # Target lost: the detector re-confirms it over several frames when it
                # comes back, so take its new position directly instead of gating it
                # against a stale one (which would reject it forever if it moved).
                have_target = False
                rejected = 0

            if not at_home and time.time() - last_tracked > args.home_after_s:
                print(f"no tracked target for {args.home_after_s:.0f} s -- returning to home pose")
                move_to_home(robot, step_deg=args.max_step_deg)
                at_home, have_target, rejected = True, False, 0
                t_prev = time.time()

            draw(color, det, fps)
            cv2.putText(color, f"tracking target: {smoothed_target.round(3)}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Visual servo", color)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        robot.disconnect()


if __name__ == "__main__":
    main()
