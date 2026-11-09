"""Measure how far the wall is from the arm, the way rod_servo reports it: for the
ground station's "too close" warning (NEAR_WALL_M in real/ground_station.py).

The distance is rod_servo's ahead_m (Calibration.depth_ahead_m): from the depth
alone, the median depth of the image's central third along the optical axis,
less the arm base's own depth -- no tags needed. Where the board is in view, the
wall fit through it (so101.wall_collision.WallTracker, as in rod_servo) is
printed too: its perpendicular distance from the base, for comparison (the two
agree for a wall facing the camera). Put the camera (the drone) at the closest
distance that is still fine, the wall in the middle of the view, and read it off;
on quit the median of the last few seconds is printed as the line to paste.
Frames with no depth in the middle (closer than the camera's minimum range,
~0.2 m, or the lens covered: ahead_m 0, which the ground station warns about
too) are shown but left out of it.

rod_servo must not be running (it holds the camera). The arm is not used: keep
it out of the middle of the view (at home).

    conda activate lerobot
    python -m tools.measure_wall_distance            # q / Esc / Ctrl-C to stop
    python -m tools.measure_wall_distance --display none --seconds 5
"""

import argparse
import json
import os
import time
from collections import deque

import cv2
import numpy as np

from real.rod_common import CALIB_PATH, WALL_BOARD_PATH, Calibration

WIN = "Wall distance"
KEEP_S = 3.0   # the printed result: median over this many last seconds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", default=CALIB_PATH)
    p.add_argument("--board", default=WALL_BOARD_PATH, help="the board's layout, as rod_servo --board")
    p.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0: on q / Esc / Ctrl-C)")
    p.add_argument("--display", choices=("window", "none"),
                   default="window" if os.environ.get("DISPLAY") else "none")
    args = p.parse_args()

    import pyrealsense2 as rs

    from so101.apriltag_grid import AprilTagDetector, camera_matrix
    from so101.board import board_pose, tag_corners, tags_center
    from so101.camera_config import start_camera
    from so101.wall_collision import WallTracker, depth_to_points

    board = json.load(open(args.board))
    calib = Calibration(args.calib)
    pipeline, _, intr, depth_scale = start_camera()
    depth_profile = pipeline.get_active_profile().get_stream(rs.stream.depth).as_video_stream_profile()
    depth_intr = depth_profile.get_intrinsics()
    ex = depth_profile.get_extrinsics_to(pipeline.get_active_profile().get_stream(rs.stream.color))
    depth_R, depth_t = np.array(ex.rotation).reshape(3, 3), np.array(ex.translation)  # p_color = p @ R + t
    K = camera_matrix(intr)
    detector = AprilTagDetector(board["tag_size_m"])
    corners = tag_corners(board)
    tracker = WallTracker(calib.R, calib.t)
    if args.display == "window":
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    recent = deque()   # (time, ahead m, wall m or None)
    t0 = t_print = time.time()
    try:
        while not args.seconds or time.time() - t0 < args.seconds:
            frames = pipeline.wait_for_frames(5000)
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data()).copy()
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
            now = time.time()
            ahead = calib.depth_ahead_m(depth_m)
            bp = board_pose(detector.detect(color, intr, pose=False), corners, intr, K)
            # the wall fit goes through the board where its tags in view are (as rod_servo's)
            anchor = (calib.to_cam_metric(calib.to_base(bp[0] @ tags_center(corners, bp[3]) + bp[1]))
                      if bp is not None else None)
            wall = tracker.update(depth_to_points(depth_m, depth_intr, stride=5) @ depth_R + depth_t, anchor)
            wall_m = float(wall.distance(np.zeros(3))) if wall is not None else None
            if ahead:
                recent.append((now, ahead, wall_m))
            while recent and now - recent[0][0] > KEEP_S:
                recent.popleft()

            text = ("no depth ahead: too close, or covered" if not ahead else f"ahead {ahead:.3f} m from the arm base") + (
                f"   (wall fit {wall_m:.3f} m)" if wall_m is not None else "")
            if now - t_print >= 0.5:
                t_print = now
                print(text, flush=True)
            if args.display == "window":
                h, w = color.shape[:2]
                cv2.rectangle(color, (w // 3, h // 3), (2 * w // 3, 2 * h // 3), (0, 255, 255), 2)  # ahead's region
                for c, t in (((0, 0, 0), 5), ((0, 255, 255) if ahead else (0, 0, 255), 2)):
                    cv2.putText(color, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, t, cv2.LINE_AA)
                cv2.imshow(WIN, color)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        if args.display == "window":
            cv2.destroyAllWindows()

    if not recent:
        print("nothing measured -- is the wall in the middle of the view, farther than ~0.2 m from the camera?")
        return 1
    a = np.array([x for _, x, _ in recent])
    wm = [x for _, _, x in recent if x is not None]
    print(f"\nlast {KEEP_S:.0f} s: ahead median {np.median(a):.3f} m (min {a.min():.3f}, max {a.max():.3f}, "
          f"{len(a)} frames)" + (f"; wall fit median {np.median(wm):.3f} m" if wm else ""))
    print(f"for real/ground_station.py:  NEAR_WALL_M = {np.median(a):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
