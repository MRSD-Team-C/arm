"""Collect hand-guided rod contacts on the tag board, for calibrating the
camera->base transform together with the rod arm's kinematics
(real/calibrate_tag_robot.py).

The board is the visual servo's target board, calibration/target_board.pdf
(tools/make_tag_board.py --target; --board for another, e.g. the older
calibration/tag_board.json), so calibration and operation see the same print.
Its JSON must give the tags and circles as printed (--measured-tag-mm /
--measured-bar-mm). Glue it to something rigid and flat. Torque is
released so the arm can be moved by hand. Click the circle you are about to
touch, press the rod's flat face flush onto it, centered on the 10 mm inner ring, hold still and press SPACE.
Over FRAMES frames each capture records:
  - the board pose in the camera frame, from the corners of whichever tags
    are visible at their printed positions (both tags: steadier)
  - the 6 joint angles
  - D435 depth at each visible tag's center, to check the tag scale
It is rejected if the arm or the board moved meanwhile.

Touch each circle with 2-3 wrist poses (rod_tilt + and -, wrist_roll), and
move the board between batches: flat, tilted ~30 deg two ways, nearer and
farther. ~40 captures in all. Captures are appended to OUT_PATH across runs
(--fresh starts over, keeping the old file as .bak).

Controls:
  click       select the circle to touch
  SPACE / c   capture
  u           undo the last capture
  q / Esc     save and quit

    conda activate lerobot
    python -m real.collect_tag_calibration
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

from lerobot.robots.so_follower import SO101FollowerConfig
from real.rod_follower import SO101RodFollower, motor
from so101.apriltag_grid import (AprilTagDetector, camera_matrix, distorted_to_pinhole, estimate_pose,
                                 project_points, tag_object_corners)
from so101.camera_config import start_camera
from so101.ik import Chain, ROD_TIP_LINK, ROD_URDF

from real.rod_common import PORT   # the follower by its USB serial (never another arm on ttyACM0)
ROBOT_ID = "my_awesome_follower_arm"
CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
BOARD_PATH = os.path.join(CALIB_DIR, "target_board.json")
OUT_PATH = os.path.join(CALIB_DIR, "tag_calibration_points.json")

WIN = "Tag-board calibration capture"
FRAMES = 10            # per capture, ~0.3 s
MAX_Q_STD_DEG = 0.3    # stillness during a capture
MAX_T_STD_M = 0.001
CLICK_PX = 40
FACE_M = 0.010         # each circle's inner ring, the rod's face (tools.make_tag_board FACE_MM), before print scaling


def tag_corners(board):
    """Each board tag's corners in the board (= reference tag) frame, by id."""
    c = tag_object_corners(board["tag_size_m"])
    return {board["ref_id"]: c, board["aux_id"]: c + np.array(board["aux_in_ref_m"])}


def board_pose(detections, corners, intr, K):
    """(R, t, reproj_px, ids): board -> camera, from every visible board tag."""
    use = [d for d in detections if d.id in corners]
    if not use:
        return None
    obj = np.vstack([corners[d.id] for d in use])
    px = np.vstack([distorted_to_pinhole(intr, d.corners) for d in use])
    pose = estimate_pose(obj, px, K)
    if pose is None:
        return None
    _, t, R, err = pose
    return R, t, err, sorted(d.id for d in use)


def depth_at(depth_m, uv, r=3):
    """Median valid depth in a (2r+1)^2 patch, or None."""
    if not np.all(np.isfinite(uv)):
        return None
    u, v = np.round(uv).astype(int)
    patch = depth_m[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1]
    patch = patch[patch > 0]
    return float(np.median(patch)) if patch.size else None


def mean_rotation(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def summarize(buf, circle, names, board):
    """One capture from FRAMES frames, or an error string if something moved."""
    q = np.array([b["q"] for b in buf])
    t = np.array([b["t"] for b in buf])
    q_std, t_std = float(q.std(0).max()), float(t.std(0).max())
    if q_std > MAX_Q_STD_DEG or t_std > MAX_T_STD_M:
        return f"moved during the capture (joints {q_std:.2f} deg, board {t_std * 1e3:.1f} mm std): hold still"
    R, t_mean = mean_rotation([b["R"] for b in buf]), t.mean(0)
    depth = {}
    for tid, center in ((board["ref_id"], np.zeros(3)), (board["aux_id"], np.array(board["aux_in_ref_m"]))):
        d = [b["depth"][tid] for b in buf if b["depth"].get(tid) is not None]
        if d:
            depth[str(tid)] = {"depth_m": float(np.median(d)), "pnp_z_m": float((R @ center + t_mean)[2])}
    return {
        "i": circle["i"], "j": circle["j"], "circle_xyz_m": circle["xyz_m"],
        "joint_names": names, "q_deg": q.mean(0).round(3).tolist(),
        "R_cam_board": R.tolist(), "t_cam_board": t_mean.tolist(),
        "tags": sorted({i for b in buf for i in b["ids"]}),
        "reproj_px": float(np.mean([b["err"] for b in buf])),
        "tag_depth": depth, "q_std_deg": q_std, "t_std_mm": t_std * 1e3,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="start a new point file (the old one is kept as .bak)")
    ap.add_argument("--board", default=BOARD_PATH, help="the board's layout (tools.make_tag_board)")
    args = ap.parse_args()

    board = json.load(open(args.board))
    print(f"board {os.path.basename(args.board)}: tag {board['tag_size_m'] * 1e3:.1f} mm, {len(board['circles'])} circles")
    corners = tag_corners(board)
    circles = board["circles"]
    circle_pts = np.array([c["xyz_m"] for c in circles])
    face_r = FACE_M * board.get("print", {}).get("layout_scale", 1.0) / 2   # the ring to align the face on
    chain = Chain(ROD_URDF, tip=ROD_TIP_LINK)

    points = []
    if os.path.exists(OUT_PATH):
        if args.fresh:
            os.replace(OUT_PATH, OUT_PATH + ".bak")
        else:
            old = json.load(open(OUT_PATH))
            if old.get("board") != board:
                raise SystemExit(f"{OUT_PATH} was collected with a different board than {args.board} (tag size or layout); "
                                 "its board poses would not match. Use --fresh, or restore that board file.")
            points = old["points"]
    print(f"{len(points)} captures so far")

    robot = SO101RodFollower(SO101FollowerConfig(port=PORT, id=ROBOT_ID))
    robot.bus.connect()
    if not robot.bus.is_calibrated:
        robot.bus.disconnect(disable_torque=False)
        raise SystemExit("motor calibration differs from the calibration file -- run tools.write_wrist_ab_calibration")
    input("The torque will be released and the arm will go limp. Hold it, then press Enter... ")
    robot.bus.disable_torque()

    pipeline, align, intr, depth_scale = start_camera()
    K = camera_matrix(intr)
    detector = AprilTagDetector(board["tag_size_m"])
    intrinsics = {"width": intr.width, "height": intr.height, "fx": intr.fx, "fy": intr.fy,
                  "ppx": intr.ppx, "ppy": intr.ppy, "model": str(intr.model), "coeffs": list(intr.coeffs)}

    state = {"selected": None, "uv": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and state["uv"] is not None:
            d = np.linalg.norm(state["uv"] - [x, y], axis=1)
            d[~np.isfinite(d)] = np.inf
            k = int(np.argmin(d))
            if d[k] < CLICK_PX:
                state["selected"] = k

    def save():
        with open(OUT_PATH, "w") as f:
            json.dump({"board": board, "urdf": os.path.relpath(ROD_URDF, os.path.dirname(CALIB_DIR)),
                       "intrinsics": intrinsics, "points": points}, f, indent=1)

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    buf, status = None, "click a circle, touch it with the rod's face, SPACE"
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames())
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data()).copy()
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
            pos = robot.bus.sync_read("Present_Position")
            q_deg = np.array([pos[motor(j)] for j in chain.names])

            dets = detector.detect(color, intr)
            pose = board_pose(dets, corners, intr, K)
            for d in dets:
                col = (0, 255, 0) if d.id in corners else (0, 140, 255)
                cv2.polylines(color, [np.round(d.corners).astype(np.int32)], True, col, 2, cv2.LINE_AA)
            state["uv"] = None
            if pose is not None:
                R, t, err, ids = pose
                state["uv"] = uv = project_points(intr, circle_pts @ R.T + t)
                edge = project_points(intr, (circle_pts + [board["circle_diameter_m"] / 2, 0, 0]) @ R.T + t)
                ring = project_points(intr, (circle_pts + [face_r, 0, 0]) @ R.T + t)
                counts = {}
                for p in points:
                    counts[(p["i"], p["j"])] = counts.get((p["i"], p["j"]), 0) + 1
                for k, c in enumerate(circles):
                    if not np.all(np.isfinite(uv[k])):
                        continue
                    r = max(4, int(np.linalg.norm(edge[k] - uv[k])))
                    r_face = max(2, int(round(np.linalg.norm(ring[k] - uv[k]))))
                    sel = k == state["selected"]
                    col = (255, 0, 255) if sel else (255, 200, 0)
                    center = tuple(np.round(uv[k]).astype(int))
                    cv2.circle(color, center, r, col, 1, cv2.LINE_AA)                      # outer circle: which one
                    cv2.circle(color, center, r_face, col, 2 if sel else 1, cv2.LINE_AA)   # inner ring: align the face
                    cv2.circle(color, center, 1, col, -1)                                  # the point that is fit
                    n = counts.get((c["i"], c["j"]), 0)
                    cv2.putText(color, f"{c['i']},{c['j']}" + (f" x{n}" if n else ""),
                                tuple(np.round(uv[k] + [r + 2, r + 2]).astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)
                if buf is not None:
                    tag_depth = {}
                    for tid, center in ((board["ref_id"], np.zeros(3)),
                                        (board["aux_id"], np.array(board["aux_in_ref_m"]))):
                        if tid in ids:
                            tag_depth[tid] = depth_at(depth_m, project_points(intr, R @ center + t)[0])
                    buf.append({"R": R, "t": t, "err": err, "ids": ids, "q": q_deg, "depth": tag_depth})
            elif buf is not None:
                buf, status = None, "board lost during the capture: retry"

            if buf is not None and len(buf) >= FRAMES:
                res = summarize(buf, circles[state["selected"]], chain.names, board)
                buf = None
                if isinstance(res, str):
                    status = res
                else:
                    points.append(res)
                    save()
                    status = (f"captured #{len(points)} at ({res['i']},{res['j']}), tags {res['tags']}, "
                              f"reproj {res['reproj_px']:.2f} px")
                    print(status)

            sel = circles[state["selected"]] if state["selected"] is not None else None
            hud = [f"captures {len(points)}   selected {'(%d,%d)' % (sel['i'], sel['j']) if sel else '-'}   "
                   f"tags {pose[3] if pose else '-'}   reproj {pose[2]:.2f} px" if pose else
                   f"captures {len(points)}   board not visible",
                   "q " + " ".join(f"{v:+.1f}" for v in q_deg) + "   (B, A = last two)",
                   status]
            for n, line in enumerate(hud):
                cv2.putText(color, line, (10, 25 + 24 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            if buf is not None:
                cv2.putText(color, "CAPTURING - hold still", (10, 25 + 24 * len(hud)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow(WIN, color)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord(" "), ord("c")) and buf is None:
                if state["selected"] is None:
                    status = "click the circle you are touching first"
                elif pose is None:
                    status = "board not visible"
                else:
                    buf, status = [], "capturing..."
            if key == ord("u") and points:
                p = points.pop()
                save()
                status = f"removed capture at ({p['i']},{p['j']}); {len(points)} left"
    finally:
        save()
        pipeline.stop()
        cv2.destroyAllWindows()
        robot.bus.disconnect(disable_torque=False)
        print(f"saved {len(points)} captures to {OUT_PATH}")


if __name__ == "__main__":
    main()
