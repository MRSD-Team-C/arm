"""Collect (camera-frame, robot-frame) point pairs for hand-eye calibration
between the overhead RealSense camera and the SO-101 base frame beneath it.

Torque is disabled so you can move the arm by hand. Move the tip to touch
the red target circle (move the circle between captures too, spread the
points out in 3D -- not all on one plane), then press SPACE/c to record:
  - the circle's 3D position in the camera's optical frame
    (red_circle_detector.RedCircleDetector, needs a *confirmed* detection)
  - the arm tip's position in the robot base frame, from forward kinematics
    on the current joint angles

Collect at least 6-8 points, ideally 10+, before running calibrate_transform.py.

Controls:
  SPACE / c   capture a point (needs a confirmed circle detection)
  q / Esc     quit and save

    conda activate lerobot
    python -m real.collect_calibration_data
"""

import json
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs

from so101.ik import Chain
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from so101.red_circle_detector import RedCircleDetector, draw

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"
CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
OUT_PATH = os.path.join(CALIB_DIR, "calibration_points.json")


def main():
    chain = Chain()

    robot = SO101Follower(SO101FollowerConfig(port=PORT, id=ROBOT_ID))
    robot.connect()
    robot.bus.disable_torque()  # freely movable by hand while collecting

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color)

    detector = RedCircleDetector()
    points = []

    print("Move the arm by hand to touch the target circle.")
    print("Press SPACE to capture, q/Esc to quit and save.")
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

            draw(color, det, fps)
            cv2.putText(color, f"captured: {len(points)}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Calibration capture", color)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            if key in (ord("c"), ord(" ")):
                if det is None or not det.confirmed or det.xyz_m is None:
                    print("no confirmed circle with valid depth -- not captured")
                    continue
                obs = robot.get_observation()
                q_deg = [obs[f"{name}.pos"] for name in chain.names]
                robot_xyz = chain.fk(np.radians(q_deg))[:3, 3]
                points.append({
                    "cam_xyz": list(det.xyz_m),
                    "robot_xyz": robot_xyz.tolist(),
                    "q_deg": q_deg,
                })
                print(f"[{len(points)}] cam={tuple(round(v, 4) for v in det.xyz_m)}  "
                      f"robot={tuple(round(v, 4) for v in robot_xyz)}")
                with open(OUT_PATH, "w") as f:
                    json.dump(points, f, indent=2)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        robot.disconnect()
        print(f"saved {len(points)} points to {OUT_PATH}")


if __name__ == "__main__":
    main()
