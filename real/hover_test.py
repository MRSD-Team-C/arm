"""Hover test of the camera->base calibration (real/calibrate_tag_robot.py,
calibration/tag_robot_calibration.json) on the rod arm.

Click a circle on the tag board (calibration/target_board.json, --board): the board pose
is frozen (mean of the last second, two-tag frames preferred) and a path is
planned from the current pose and drawn. g moves the rod there: a wall-safe
transit to --standoff-mm out along the board normal, then straight in along
the normal to --height-mm above the circle, the rod's axis on the normal, and
it holds. Where the real rod sits relative to the circle is the calibration
+ IK error at that spot; [ and ] step the height down / up (to 2 mm) to judge
it. The model's rod is drawn on the video (green; the dot is its face
center): its offset from the real rod in the image is the calibration error.
Keep the board still once you have clicked.

The calibration is applied as fitted: camera points c -> base R (k c) + t,
D and L in the chain, and the joint zero offsets in software (model angle =
servo reading + offset). IK and planning work on model angles, with the limits
narrowed so the servo readings stay inside the URDF's.

Controls (video window):
  click     pick a circle and plan to it (shown in yellow)
  g / SPACE go (replans first if the arm has moved since the click)
  [ / ]     hover lower / higher
  r         back out along the normal to the standoff, then hold
  x         stop: hold where the arm is now
  q / Esc   back out if hovering, then quit; the torque stays on (--release-on-exit)

    conda activate lerobot
    python -m real.hover_test
    python -m real.hover_test --sim     # no torque: the screen arm follows the plan
    python -m real.hover_test --release # just let the arm go limp (support it)
"""

import argparse
import json
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from real.collect_tag_calibration import BOARD_PATH, board_pose, mean_rotation, tag_corners
from real.rod_common import CALIB_PATH, PORT, Calibration, PlanError, make_robot, plan_contact, start_robot
from real.rod_follower import action, motor, read_q
from so101.apriltag_grid import AprilTagDetector, camera_matrix, project_points
from so101.camera_config import start_camera
from so101.ik import ROD_Q_REST
from so101.wall_collision import ArmCollisionModel, Wall, densify, plan_line

WIN = "Hover test"
HEIGHTS_MM = [2, 5, 10, 15, 20, 30, 40]
MAX_LAG_DEG = 8.0          # stop advancing along the path while a joint lags its command by more
CLICK_PX = 40
POSE_WINDOW_S = 1.0        # board poses averaged when a circle is clicked
MAX_POSE_SPREAD_M = 0.0015
BOARD_MOVED_M = 0.003      # warn when the live board pose drifts this far from the frozen one


@dataclass
class Target:
    circle: dict
    point: np.ndarray       # circle center, base frame
    n: np.ndarray           # board normal out of the paper (toward the robot), base frame
    R_board: np.ndarray     # board axes in the base frame
    t_cam: np.ndarray       # frozen board pose in the camera, for the moved-board check
    h: float                # hover height, m
    standoff: float         # approach line start, m


def surface_model(chain, target, h, clearance):
    wall = Wall(target.n, target.point)
    if wall.n @ target.n < 0:
        raise PlanError("the board's printed side faces away from the robot base")
    return ArmCollisionModel(chain, wall, clearance=clearance, tip_clearance=min(0.005, h / 2))


def plan_hover(chain, q_start, target, clearance, max_angle_deg, prefix=()):
    """Waypoints (model angles) from q_start (or the end of `prefix`) to hover over target."""
    model = surface_model(chain, target, target.h, clearance)
    p = plan_contact(chain, model, q_start, target.point, target.n, target.h, target.standoff, max_angle_deg,
                     prefix=prefix)
    wps = p["prefix"] + p["transit"][1 if p["prefix"] else 0:] + p["line"][::-1][1:]
    return dict(waypoints=wps, q_hover=p["q_contact"], angle_deg=p["angle_deg"], kind=p["kind"],
                standoff=p["standoff_m"])


def line_to(chain, q_start, target, h, clearance, min_length=None):
    """Waypoints moving the rod straight along the normal from q_start to height h, or None."""
    model = surface_model(chain, target, min(h, target.h), clearance)
    out = plan_line(chain, model, q_start, target.point + h * target.n, -target.n, min_length=min_length)
    return None if out is None else out["waypoints"]


def hover_report(chain, q, target):
    """Model tip vs the circle: (dx, dy, height) m in the board frame, axis error deg."""
    T = chain.fk(q)
    d = target.R_board.T @ (T[:3, 3] - target.point)
    ang = np.degrees(np.arccos(np.clip(T[:3, 2] @ -target.n, -1, 1)))
    return d, ang


def frozen_board(poses, now):
    """Mean board pose (R, t, ids) over the last POSE_WINDOW_S, two-tag frames preferred, or an error string."""
    recent = [p for p in poses if now - p[0] <= POSE_WINDOW_S]
    two = [p for p in recent if len(p[3]) == 2]
    use = two if len(two) >= 5 else recent
    if len(use) < 5:
        return "board not seen steadily: show it to the camera"
    t = np.array([p[2] for p in use])
    if np.max(t.std(0)) > MAX_POSE_SPREAD_M:
        return f"board moving ({np.max(t.std(0)) * 1e3:.1f} mm): hold it still"
    return mean_rotation([p[1] for p in use]), t.mean(0), sorted({i for p in use for i in p[3]})


def connect_robot(args, chain, lo, hi):
    robot = make_robot(PORT, args.step_deg + MAX_LAG_DEG + 2.0, args.release_on_exit)
    try:
        robot.bus.connect()
    except Exception as e:
        if not args.sim:
            raise
        print(f"--sim: no arm ({e}); starting from the rest pose")
        return None, np.clip(np.nan_to_num(ROD_Q_REST), lo, hi)
    pos = robot.bus.sync_read("Present_Position")
    q = np.array([pos[motor(j)] for j in chain.names])
    lo_d, hi_d = np.degrees(lo), np.degrees(hi)
    outside = [f"  {j}: {v:.1f} deg, limits {lo_d[i]:.1f}..{hi_d[i]:.1f}"
               for i, (j, v) in enumerate(zip(chain.names, q)) if not lo_d[i] <= v <= hi_d[i]]
    if args.sim:
        robot.bus.disconnect(disable_torque=False)
        if outside:
            print("--sim: starting clamped into the limits:\n" + "\n".join(outside))
        return None, np.clip(np.radians(q), lo, hi)
    if outside:   # not a stop: the arm holds where it is and the first path brings it back
        print("note: starting outside the URDF limits:\n" + "\n".join(outside))
    input("The torque goes on and the arm holds this pose; while the servos are configured it goes limp for a "
          "moment (support it if it is raised). Then press Enter... ")
    start_robot(robot)
    return robot, read_q(robot, chain.names)


def release_torque():
    """Let the arm go limp (the runs leave the torque on so it holds its pose)."""
    robot = make_robot(PORT)
    robot.bus.connect()
    input("The arm goes limp: support it, then press Enter... ")
    robot.bus.disable_torque()
    robot.bus.disconnect(disable_torque=False)
    print("torque released")


def draw_rod(img, intr, calib, chain, q, color):
    T = chain.fk(q)
    tip = T[:3, 3]
    uv = project_points(intr, calib.to_cam(np.array([tip - calib.L * T[:3, 2], tip])))
    if np.all(np.isfinite(uv)):
        a, b = np.round(uv).astype(int)
        cv2.line(img, tuple(a), tuple(b), color, 3, cv2.LINE_AA)
        cv2.circle(img, tuple(b), 5, color, -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=CALIB_PATH)
    ap.add_argument("--board", default=BOARD_PATH, help="the board's layout (tools.make_tag_board)")
    ap.add_argument("--height-mm", type=float, default=20.0, help="hover height above the circle")
    ap.add_argument("--standoff-mm", type=float, default=60.0, help="where the straight approach starts")
    ap.add_argument("--clearance", type=float, default=0.03, help="arm body <-> board plane, m")
    ap.add_argument("--max-angle-deg", type=float, default=3.0, help="refuse targets the rod can't face closer")
    ap.add_argument("--step-deg", type=float, default=0.5, help="max joint change per tick (~30 Hz) along the path")
    ap.add_argument("--sim", action="store_true", help="no torque: the screen arm follows the plan instantly")
    ap.add_argument("--release-on-exit", action="store_true", help="disable torque when quitting")
    ap.add_argument("--release", action="store_true", help="only release the torque (support the arm) and exit")
    args = ap.parse_args()
    if args.release:
        return release_torque()

    board = json.load(open(args.board))
    calib = Calibration(args.calib)
    if abs(calib.tag_size_m - board["tag_size_m"]) > 1e-6:
        raise SystemExit(f"{args.calib} was fit with {calib.tag_size_m * 1e3:.2f} mm tags, "
                         f"{args.board} says {board['tag_size_m'] * 1e3:.2f} mm")
    chain, off, lo, hi = calib.chain()
    names = chain.names
    print(f"calibration: {calib.summary}")
    print("joint zero offsets (deg): " + "  ".join(f"{n} {np.degrees(o):+.2f}" for n, o in zip(names, off) if o))

    robot, q_read = connect_robot(args, chain, lo, hi)
    q_meas = q_read + off                      # model angles from here on
    cmd = q_meas.copy()
    corners = tag_corners(board)
    circles = board["circles"]
    circle_pts = np.array([c["xyz_m"] for c in circles])

    pipeline, align, intr, _ = start_camera()
    K = camera_matrix(intr)
    detector = AprilTagDetector(board["tag_size_m"])
    poses = deque(maxlen=90)

    state = {"sel": None, "uv": None}
    target = None                              # where the arm hovers / is going
    pending, plan = None, None                 # a clicked target and its plan, until g
    path, idx = None, 0
    mode, after = "idle", None                 # idle | moving | hover; after: mode on arrival ("quit" ends)
    arrived_t, reported = None, True
    status, status_err = "click a circle", False

    def say(msg, error=False):
        """Status line on the video (red for a refusal) and in the terminal."""
        nonlocal status, status_err
        status, status_err = msg, error
        print(("REFUSED " if error else "") + msg)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and state["uv"] is not None:
            d = np.linalg.norm(state["uv"] - [x, y], axis=1)
            d[~np.isfinite(d)] = np.inf
            k = int(np.argmin(d))
            if d[k] < CLICK_PX:
                state["click"] = k

    def retreat_prefix():
        """From hovering (or a stopped approach): straight back out to the standoff."""
        if mode != "hover" or target is None:
            return [cmd]
        wps = line_to(chain, cmd, target, target.standoff, args.clearance, min_length=0.005)
        return wps if wps is not None else [cmd]

    def make_plan(k, board_pose_frozen):
        R_n, t_n, ids = board_pose_frozen
        c = circles[k]
        R_b = calib.R @ R_n
        tgt = Target(c, calib.to_base(R_n @ np.array(c["xyz_m"]) + t_n), R_b[:, 2], R_b, t_n,
                     args.height_mm / 1000, args.standoff_mm / 1000)
        t0 = time.time()
        p = plan_hover(chain, cmd, tgt, args.clearance, args.max_angle_deg, prefix=retreat_prefix())
        p["start"], p["ids"], p["secs"] = cmd.copy(), ids, time.time() - t0
        return tgt, p

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames())
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            img = np.asanyarray(color_frame.get_data()).copy()
            now = time.time()
            dets = detector.detect(img, intr)
            pose = board_pose(dets, corners, intr, K)
            if pose is not None:
                poses.append((now, pose[0], pose[1], pose[3]))

            # --- arm: follow the path, one sample per tick, pausing while a joint lags
            if robot is not None:
                q_meas = read_q(robot, names) + off
            if path is not None:
                lag = np.max(np.abs(cmd - q_meas)) if robot is not None else 0.0
                if lag <= np.radians(MAX_LAG_DEG):
                    idx = min(idx + 1, len(path) - 1)
                    cmd = path[idx]
                if idx == len(path) - 1:
                    path, mode, arrived_t, reported = None, after, now, False
                    if mode == "quit":
                        break
            if robot is not None:
                robot.send_action(action(names, cmd - off))
            else:
                q_meas = cmd.copy()

            # --- input
            key = cv2.waitKey(1) & 0xFF
            click = state.pop("click", None)
            if click is not None and mode != "moving":
                name = f"({circles[click]['i']},{circles[click]['j']})"
                state["sel"], state["sel_ok"] = click, False
                pending, plan = None, None
                fb = frozen_board(poses, now)
                if isinstance(fb, str):
                    say(f"{name}: {fb}", True)
                else:
                    try:
                        pending, plan = make_plan(click, fb)
                        state["sel_ok"] = True
                        say(f"{name}: {plan['kind']} path, rod {plan['angle_deg']:.1f} deg off normal, "
                            f"tags {plan['ids']}, planned in {plan['secs']:.1f} s -- g to go")
                    except PlanError as e:
                        say(f"{name}: {e}", True)
            if key in (ord("g"), ord(" ")) and mode != "moving":
                if plan is None:
                    say("click a reachable circle first", True)
                else:
                    if np.max(np.abs(plan["start"] - cmd)) > np.radians(0.5):
                        try:
                            plan = plan_hover(chain, cmd, pending, args.clearance, args.max_angle_deg,
                                              prefix=retreat_prefix()) | {"start": cmd.copy()}
                        except PlanError as e:
                            pending, plan = None, None
                            say(f"replan failed: {e}", True)
                    if plan is not None:
                        path, idx = densify(plan["waypoints"], np.radians(args.step_deg)), 0
                        target, pending, plan = pending, None, None
                        mode, after = "moving", "hover"
                        say(f"going to ({target.circle['i']},{target.circle['j']}) at {target.h * 1e3:.0f} mm")
            if key in (ord("["), ord("]")) and mode == "hover":
                hs = [h for h in HEIGHTS_MM if (h < target.h * 1e3 - 0.5 if key == ord("[") else h > target.h * 1e3 + 0.5)]
                if hs:
                    h = (hs[-1] if key == ord("[") else hs[0]) / 1000
                    wps = line_to(chain, cmd, target, h, args.clearance)
                    if wps is None:
                        say(f"can't move straight to {h * 1e3:.0f} mm", True)
                    else:
                        target.h = h
                        path, idx, mode, after = densify(wps, np.radians(args.step_deg)), 0, "moving", "hover"
                        say(f"height {h * 1e3:.0f} mm")
            if key == ord("r") and mode == "hover":
                wps = retreat_prefix()
                path, idx, mode, after = densify(wps, np.radians(args.step_deg)), 0, "moving", "idle"
                say("backing out")
            if key == ord("x"):
                cmd, path, mode = q_meas.copy(), None, "idle"
                say("stopped: holding here")
            if key in (ord("q"), 27):
                if mode == "hover":            # back out along the normal first
                    wps = retreat_prefix()
                    path, idx, mode, after = densify(wps, np.radians(args.step_deg)), 0, "moving", "quit"
                    say("backing out, then quitting (q again: quit now)")
                else:                          # idle, or moving: stop where it is
                    cmd = q_meas.copy() if mode == "moving" else cmd
                    break

            # --- report once settled at the hover
            if mode == "hover" and not reported and now - arrived_t > 1.5:
                d, ang = hover_report(chain, q_meas, target)
                lag = np.degrees(cmd - q_meas)
                print(f"hover over ({target.circle['i']},{target.circle['j']}) at {target.h * 1e3:.0f} mm: model tip "
                      f"dx {d[0] * 1e3:+.1f} dy {d[1] * 1e3:+.1f} mm, height {d[2] * 1e3:.1f} mm, axis {ang:.1f} deg off; "
                      f"command - measured (deg) " + " ".join(f"{v:+.1f}" for v in lag))
                reported = True

            # --- draw
            for d_ in dets:
                cv2.polylines(img, [np.round(d_.corners).astype(np.int32)], True,
                              (0, 255, 0) if d_.id in corners else (0, 140, 255), 2, cv2.LINE_AA)
            state["uv"] = None
            if pose is not None:
                R, t = pose[0], pose[1]
                state["uv"] = uv = project_points(intr, circle_pts @ R.T + t)
                for k, c in enumerate(circles):
                    if np.all(np.isfinite(uv[k])):
                        sel = k == state["sel"]
                        col = ((255, 0, 255) if state.get("sel_ok") else (0, 0, 255)) if sel else (255, 200, 0)
                        cv2.circle(img, tuple(np.round(uv[k]).astype(int)), 14 if sel else 9, col,
                                   3 if sel else 1, cv2.LINE_AA)
            if plan is not None:
                pts = np.array([chain.fk(q)[:3, 3] for q in densify(plan["waypoints"], np.radians(3.0))])
                uvp = project_points(intr, calib.to_cam(pts))
                ok = np.all(np.isfinite(uvp), axis=1)
                if ok.sum() > 1:
                    cv2.polylines(img, [np.round(uvp[ok]).astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
            draw_rod(img, intr, calib, chain, q_meas, (0, 255, 0))

            if pending is not None and plan is None:
                pending = None
            hud = [f"{mode}" + (f" -> {after}" if mode == "moving" else "")
                   + (f"   target ({target.circle['i']},{target.circle['j']}) h {target.h * 1e3:.0f} mm" if target else "")
                   + ("   SIM" if robot is None else "")]
            if target is not None:
                d, ang = hover_report(chain, q_meas, target)
                hud.append(f"model tip vs circle: dx {d[0] * 1e3:+.1f}  dy {d[1] * 1e3:+.1f}  height {d[2] * 1e3:.1f} mm"
                           f"   axis {ang:.1f} deg")
                if pose is not None and np.linalg.norm(pose[1] - target.t_cam) > BOARD_MOVED_M:
                    hud.append(f"BOARD MOVED {np.linalg.norm(pose[1] - target.t_cam) * 1e3:.0f} mm since the click: "
                               "click again")
            hud.append("cmd-meas deg " + " ".join(f"{v:+.1f}" for v in np.degrees(cmd - q_meas))
                       + f"   tags {pose[3] if pose else '-'}")
            hud.append(status)
            for n, line in enumerate(hud):
                red = status_err and n == len(hud) - 1
                cv2.putText(img, line, (10, 25 + 24 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, line, (10, 25 + 24 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 255) if red else (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WIN, img)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        if robot is not None:
            robot.disconnect()
            print("torque " + ("released" if args.release_on_exit else "left on: the arm holds its pose"))


if __name__ == "__main__":
    main()
