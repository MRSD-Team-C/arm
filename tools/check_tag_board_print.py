"""Check the printed tag board's tag size against its layout, from the camera.

A printer scales a page uniformly, so the tags' side and the distance between
their centers should shrink by the same factor. Each tag is solved alone with
calibration/tag_board.json's tag_size_m; the distance between the two solved
centers scales with that assumed size, so
    implied tag side = tag_size_m * aux_in_ref_m / measured center distance
That is a pixel ratio, independent of the camera's distance and focal length.
On synthetic renders it reads ~0.25 mm small (the detector's corners sit a
little inside blurred edges), so it separates 37.0 from 37.6 mm but no finer;
calipers are more precise. If it disagrees with tag_size_m, rewrite the JSON with
    python -m tools.make_tag_board --measured-tag-mm <implied> --measured-bar-mm <bar>

Read-only: color stream only (1280x720 @ 15 fps also works over USB 2), no
robot. Hold or prop the board so both tags are in view, fairly face-on.

    conda activate lerobot
    python -m tools.check_tag_board_print [--frames 90]
"""

import argparse
import json
import os

import numpy as np
import pyrealsense2 as rs

from so101.apriltag_grid import AprilTagDetector, camera_matrix, distorted_to_pinhole, estimate_pose, tag_object_corners
from so101.camera_config import CAMERA_SERIAL, COLOR_MODE

BOARD_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration", "tag_board.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=90, help="frames with both tags to average")
    args = ap.parse_args()

    board = json.load(open(BOARD_PATH))
    s, centers = board["tag_size_m"], board["aux_in_ref_m"][0]
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_device(CAMERA_SERIAL)
    config.enable_stream(rs.stream.color, *COLOR_MODE[:2], rs.format.bgr8, 15)
    intr = pipeline.start(config).get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = camera_matrix(intr)
    detector, obj = AprilTagDetector(s), tag_object_corners(s)

    dists, zs, side_px, tilt = [], [], [], []
    seen = 0
    try:
        for _ in range(args.frames * 3):
            frame = pipeline.wait_for_frames().get_color_frame()
            if not frame:
                continue
            dets = {d.id: d for d in detector.detect(np.asanyarray(frame.get_data()).copy(), intr)}
            seen += 1
            if board["ref_id"] not in dets or board["aux_id"] not in dets:
                continue
            poses = []
            for tid in (board["ref_id"], board["aux_id"]):
                px = distorted_to_pinhole(intr, dets[tid].corners)
                pose = estimate_pose(obj, px, K)
                if pose is None:
                    break
                poses.append(pose)
                side_px.append(np.mean(np.linalg.norm(np.roll(px, -1, 0) - px, axis=1)))
            if len(poses) < 2:
                continue
            t0, t1 = poses[0][1], poses[1][1]
            dists.append(np.linalg.norm(t1 - t0))
            zs.append(t0[2])
            tilt.append(np.degrees(np.arccos(abs(poses[0][2][2, 2]))))
            if len(dists) >= args.frames:
                break
    finally:
        pipeline.stop()

    if len(dists) < 10:
        raise SystemExit(f"both tags (ids {board['ref_id']}, {board['aux_id']}) seen in only {len(dists)} of "
                         f"{seen} frames -- put the whole board in view and retry")
    d = float(np.median(dists))
    implied = s * centers / d
    print(f"{len(dists)} frames, board ~{np.median(zs):.2f} m away, tilted {np.median(tilt):.0f} deg, "
          f"tag ~{np.median(side_px):.0f} px")
    print(f"tag_board.json: tag {s * 1e3:.2f} mm, centers {centers * 1e3:.1f} mm apart")
    print(f"per-tag PnP center distance {d * 1e3:.2f} mm (spread {np.std(dists) * 1e3:.2f})")
    print(f"-> tag side implied by the layout: {implied * 1e3:.2f} mm "
          f"({(implied / s - 1) * 100:+.1f} % vs the JSON)")


if __name__ == "__main__":
    main()
