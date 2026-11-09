"""Check the printed target wall's tag size against its layout, from the camera.

A printer scales a page uniformly, so the tags' side and the distance between
their centers should shrink by the same factor. Each tag is solved alone with
calibration/wall_board.json's tag_size_m; the distance between two solved
centers scales with that assumed size, so for every pair of tags in view on
the same sheet (the seams are hand-butted)
    implied tag side = tag_size_m * JSON center distance / measured center distance
That is a pixel ratio, independent of the camera's distance and focal length.
On synthetic renders it reads ~0.25 mm small (the detector's corners sit a
little inside blurred edges), so it separates 37.0 from 37.6 mm but no finer;
calipers are more precise. If it disagrees with tag_size_m, rewrite the JSON with
    python -m tools.make_tag_board --wall --measured-tag-mm <implied> --measured-bar-mm <bar>

Read-only: color stream only (1280x720 @ 15 fps also works over USB 2), no
robot. Hold or prop a sheet so two of its tags are in view, fairly face-on.

    conda activate lerobot
    python -m tools.check_tag_board_print [--frames 90]
"""

import argparse
import itertools
import json
import os

import numpy as np
import pyrealsense2 as rs

from so101.apriltag_grid import AprilTagDetector, camera_matrix, distorted_to_pinhole
from so101.board import tag_corners
from so101.camera_config import CAMERA_SERIAL, COLOR_MODE, set_color_exposure

BOARD_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration", "wall_board.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default=BOARD_PATH, help="the wall's layout (tools.make_tag_board --wall)")
    ap.add_argument("--frames", type=int, default=90, help="frames with two tags of one sheet to average")
    args = ap.parse_args()

    board = json.load(open(args.board))
    s = board["tag_size_m"]
    centers = {i: c.mean(axis=0) for i, c in tag_corners(board).items()}
    sheet = {t["id"]: t["sheet"] for t in board["tags"]}
    pairs = {(a, b): float(np.linalg.norm(centers[a] - centers[b]))
             for a, b in itertools.combinations(sorted(centers), 2) if sheet.get(a) == sheet.get(b)}
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_device(CAMERA_SERIAL)
    config.enable_stream(rs.stream.color, *COLOR_MODE[:2], rs.format.bgr8, 15)
    profile = pipeline.start(config)
    set_color_exposure(profile, "auto")   # a still board: the camera's own exposure
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = camera_matrix(intr)
    detector = AprilTagDetector(s)

    implied, zs, side_px, tilt = [], [], [], []
    seen = good = 0
    try:
        for _ in range(args.frames * 3):
            frame = pipeline.wait_for_frames().get_color_frame()
            if not frame:
                continue
            dets = {d.id: d for d in detector.detect(np.asanyarray(frame.get_data()).copy(), intr) if d.id in centers}
            seen += 1
            here = [(a, b) for a, b in pairs if a in dets and b in dets]
            if not here:
                continue
            good += 1
            for a, b in here:
                d = np.linalg.norm(dets[a].tvec - dets[b].tvec)
                implied.append(s * pairs[a, b] / d)
            for d in dets.values():
                px = distorted_to_pinhole(intr, d.corners)
                side_px.append(np.mean(np.linalg.norm(np.roll(px, -1, 0) - px, axis=1)))
                zs.append(d.tvec[2])
                tilt.append(np.degrees(np.arccos(abs(d.R[2, 2]))))
            if good >= args.frames:
                break
    finally:
        pipeline.stop()

    if good < 10:
        raise SystemExit(f"two tags of one sheet seen together in only {good} of {seen} frames -- "
                         f"put them in view and retry")
    m = float(np.median(implied))
    print(f"{good} frames, {len(implied)} tag pairs, board ~{np.median(zs):.2f} m away, tilted "
          f"{np.median(tilt):.0f} deg, tag ~{np.median(side_px):.0f} px")
    print(f"{os.path.basename(args.board)}: tag {s * 1e3:.2f} mm")
    print(f"-> tag side implied by the layout: {m * 1e3:.2f} mm (spread {np.std(implied) * 1e3:.2f}) "
          f"({(m / s - 1) * 100:+.1f} % vs the JSON)")


if __name__ == "__main__":
    main()
