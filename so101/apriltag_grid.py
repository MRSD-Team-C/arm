"""
AprilTag 36h11 detector that anchors a planar grid of contact points.

The tag is the only physical target. Its pose is the 6D reference (position
and orientation in the camera frame), and a square lattice in the tag plane
is projected into the color image. Every grid point inherits the tag's
orientation, so the gripper can approach it along the tag normal.

Tag frame, meters, origin at the tag center:
  +X  left edge -> right edge of an upright tag
  +Y  bottom edge -> top edge
  +Z  out of the tag, toward the camera when the printed face is visible.
      This is the surface normal for perpendicular contact.
Grid point (i, j) is at (i * spacing, j * spacing, 0) in that frame.
Its camera position is R @ p + t, and its orientation is R.

`--tag-size-mm` is the outer side of the black square. Pose distances scale
with it. The spacing trackbar is millimeters in that same plane; a spacing
equal to the tag size lands one tag-width apart on screen.

Waypoints: clicking circles builds an ordered list of contact targets. Each
one is a 6D gripper pose (gripper_frame_link, the IK tip):
  tool +Z  = -tag normal, i.e. pointing into the surface (approach direction)
  tool +X  = tag +X; rotation about the approach axis is left to wrist_roll
  position = the grid point on the tag plane
It is reported in the camera frame and, with the camera->base calibration
from real/calibrate_transform.py, in the robot base frame along with an IK
check. A 5-DOF arm only reaches some approach directions at each position,
so the check reports how close to perpendicular the arm can get.

Controls (video window):
  trackbars   spacing (mm), acceptance radius (mm), grid half-extent
  left click  add a circle as the next waypoint (click it again to remove)
  u / c       undo the last waypoint / clear all
  p           print every waypoint's 6D pose
  s           save the waypoints to --out (JSON)
  q / Esc     quit

Usage:
  python -m so101.apriltag_grid
  python -m so101.apriltag_grid --tag-size-mm 50
  python -m so101.apriltag_grid --tag-id 0 --spacing-mm 120 --radius-mm 15
  python -m so101.apriltag_grid --standoff-mm 30 --no-ik
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs

from so101.camera_config import COLOR_MODE
from so101.ik import Chain, ik

CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
CALIB_PATH = os.path.join(CALIB_DIR, "camera_robot_calibration.json")
WAYPOINTS_PATH = os.path.join(CALIB_DIR, "grid_waypoints.json")

# Tool frame from tag frame: tool +Z into the surface, tool +X along tag +X.
TOOL_FROM_TAG = np.diag([1.0, -1.0, -1.0])

# A waypoint counts as reachable within these IK errors.
REACH_POS_TOL_M = 0.005
REACH_ANGLE_TOL_DEG = 5.0


# Detector corner order: top-left, top-right, bottom-right, bottom-left
# of an upright tag. +X is to the right, +Y is up, +Z is out of the tag.
_CORNER_SIGNS = np.array([
    [-1.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
], dtype=np.float64)

_AXIS_COLORS = ((0, 0, 255), (0, 255, 0), (255, 80, 0))  # X red, Y green, Z blue
_AXIS_NAMES = ("X", "Y", "Z")
_AMBER = (0, 180, 255)
_CYAN = (255, 255, 0)
_MESH = (255, 220, 160)

WIN = "AprilTag grid"
FALLBACK_MODES = [
    (1280, 720, 15),
    (848, 480, 30),
    (848, 480, 15),
    (640, 480, 30),
    (640, 360, 30),
    (424, 240, 30),
]


@dataclass
class TagPose:
    id: int
    corners: np.ndarray       # (4, 2) detected pixels
    rvec: np.ndarray          # Rodrigues, tag -> camera
    tvec: np.ndarray          # tag origin in the camera frame, meters
    R: np.ndarray             # 3x3, tag -> camera
    reproj_px: float


@dataclass
class GridPoint:
    i: int
    j: int
    xyz_tag: np.ndarray       # meters, tag frame
    xyz_cam: np.ndarray       # meters, camera frame
    uv: np.ndarray            # pixels; nan if behind the camera
    circle_uv: np.ndarray     # (M, 2) acceptance disk, projected


@dataclass
class TagGrid:
    pose: TagPose
    spacing_m: float
    radius_m: float
    points: list
    segments_uv: np.ndarray   # (S, 2, 2) mesh edges in pixels
    axes_uv: np.ndarray       # (4, 2) origin, +X, +Y, +Z


def tag_object_corners(tag_size_m):
    return _CORNER_SIGNS * (tag_size_m / 2.0)


def camera_matrix(intr):
    return np.array([
        [intr.fx, 0.0, intr.ppx],
        [0.0, intr.fy, intr.ppy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def distorted_to_pinhole(intr, pixels):
    """Remove color-stream distortion with the RealSense model.

    Deprojection at unit depth is the camera ray. The pinhole pixel is that
    ray written with fx, fy, ppx, ppy. Pose is solved in that ideal image,
    and drawing projects back through the same model.
    """
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    out = np.empty_like(pixels)
    for i, (u, v) in enumerate(pixels):
        x, y, z = rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], 1.0)
        out[i, 0] = intr.fx * (x / z) + intr.ppx
        out[i, 1] = intr.fy * (y / z) + intr.ppy
    return out


def project_points(intr, pts_cam):
    """Project camera-frame points to color pixels. nan if behind the camera."""
    pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 3)
    out = np.full((len(pts), 2), np.nan, dtype=np.float64)
    for i, (x, y, z) in enumerate(pts):
        if z <= 1e-4:
            continue
        u, v = rs.rs2_project_point_to_pixel(intr, [float(x), float(y), float(z)])
        out[i, 0] = u
        out[i, 1] = v
    return out


def matrix_to_rpy(R):
    """roll, pitch, yaw in radians. Matches so101.ik.rpy_to_matrix:
    R = Rz(yaw) @ Ry(pitch) @ Rx(roll), with pitch held to [-90, 90] deg.
    """
    pitch = math.atan2(-R[2, 0], math.hypot(float(R[0, 0]), float(R[1, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def estimate_pose(obj_pts, pinhole_px, K):
    """Tag pose from undistorted corners.

    SQPNP, then an iterative refine. IPPE is a poor fit for this camera:
    looking nearly straight at the tag makes the plane fronto-parallel, and
    IPPE then tilts it by several degrees.
    """
    image = np.ascontiguousarray(pinhole_px, dtype=np.float64).reshape(-1, 2)
    obj = np.ascontiguousarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    dist = np.zeros(5, dtype=np.float64)
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, image, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return None
    if not ok:
        return None
    try:
        ok, rvec, tvec = cv2.solvePnP(
            obj, image, K, dist, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok:
        return None
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
    if tvec[2] <= 1e-4:
        return None
    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - image, axis=1).mean())
    return rvec, tvec, np.asarray(R, dtype=np.float64), err


def _quad_area(corners):
    x, y = corners[:, 0], corners[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


class AprilTagDetector:
    """Detect tag36h11 markers and estimate each one's pose."""

    def __init__(self, tag_size_m):
        if tag_size_m <= 0:
            raise ValueError("tag size must be positive")
        self.tag_size_m = float(tag_size_m)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self._detector = cv2.aruco.ArucoDetector(dictionary, params)
        self._obj = tag_object_corners(self.tag_size_m)

    def detect(self, bgr, intr):
        """TagPose for every visible tag, largest first. Drops a tag if pose fails."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return []
        K = camera_matrix(intr)
        found = []
        for corner, tag_id in zip(corners, ids.flatten()):
            px = np.asarray(corner, dtype=np.float64).reshape(4, 2)
            pose = estimate_pose(self._obj, distorted_to_pinhole(intr, px), K)
            if pose is None:
                continue
            rvec, tvec, R, err = pose
            found.append(TagPose(int(tag_id), px, rvec, tvec, R, err))
        found.sort(key=lambda p: -_quad_area(p.corners))
        return found


def make_lattice(half, spacing_m):
    """Tag-plane points (i, j) for i, j in [-half, half], plus mesh edges."""
    idxs = range(-int(half), int(half) + 1)
    labels = [(i, j) for j in idxs for i in idxs]
    pts = np.array([[i * spacing_m, j * spacing_m, 0.0] for i, j in labels], dtype=np.float64)
    index = {lab: k for k, lab in enumerate(labels)}
    segs = []
    for i, j in labels:
        if i < half:
            segs.append((index[(i, j)], index[(i + 1, j)]))
        if j < half:
            segs.append((index[(i, j)], index[(i, j + 1)]))
    return pts, labels, segs


def _circle_offsets(radius_m, n=32):
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=True)
    pts = np.zeros((n, 3), dtype=np.float64)
    pts[:, 0] = radius_m * np.cos(ang)
    pts[:, 1] = radius_m * np.sin(ang)
    return pts


def build_grid(pose, spacing_m, radius_m, half, intr, tag_size_m):
    """Project the lattice, the acceptance disks, and the tag axes."""
    pts_tag, labels, segs = make_lattice(half, spacing_m)
    pts_cam = (pose.R @ pts_tag.T).T + pose.tvec
    uvs = project_points(intr, pts_cam)

    circles = None
    if radius_m > 0 and len(pts_tag):
        samples = pts_tag[:, None, :] + _circle_offsets(radius_m)[None, :, :]
        flat_cam = (pose.R @ samples.reshape(-1, 3).T).T + pose.tvec
        circles = project_points(intr, flat_cam).reshape(len(pts_tag), -1, 2)

    empty = np.zeros((0, 2))
    points = [
        GridPoint(i, j, xyz_tag, xyz_cam, uv, circles[k] if circles is not None else empty)
        for k, ((i, j), xyz_tag, xyz_cam, uv) in enumerate(zip(labels, pts_tag, pts_cam, uvs))
    ]

    seg_uv = np.full((len(segs), 2, 2), np.nan)
    for s, (a, b) in enumerate(segs):
        seg_uv[s, 0] = uvs[a]
        seg_uv[s, 1] = uvs[b]

    axis_len = 0.75 * tag_size_m
    axes_cam = np.vstack([
        pose.tvec,
        pose.tvec + pose.R[:, 0] * axis_len,
        pose.tvec + pose.R[:, 1] * axis_len,
        pose.tvec + pose.R[:, 2] * axis_len,
    ])
    return TagGrid(pose, spacing_m, radius_m, points, seg_uv, project_points(intr, axes_cam))


def matrix_to_quat(R):
    """Unit quaternion (x, y, z, w) of a rotation matrix, w >= 0."""
    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def load_calibration(path):
    """(R, t) mapping camera-frame points to the robot base, or None if not calibrated."""
    try:
        with open(path) as f:
            calib = json.load(f)
    except FileNotFoundError:
        return None
    return np.array(calib["R"], dtype=np.float64), np.array(calib["t"], dtype=np.float64)


@dataclass
class Reach:
    q: np.ndarray             # joint angles, radians, in Chain.names order
    pos_err_m: float
    approach_err_deg: float   # angle between the arm's tool +Z and the wanted approach

    @property
    def ok(self):
        return self.pos_err_m <= REACH_POS_TOL_M and self.approach_err_deg <= REACH_ANGLE_TOL_DEG


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def check_reach(chain, p_base, R_base, rolls=4):
    """Best pose-IK solution for this contact pose.

    Rotation about the approach axis does not matter for contact, so a few
    tool rolls are tried and the closest to perpendicular wins. Pose IK
    trades position for orientation, so each solution is then pulled onto
    the point with position-only IK seeded from it.
    """
    best = None
    for k in range(rolls):
        target_R = R_base @ _rot_z(2.0 * math.pi * k / rolls)
        q, _, _ = ik(chain, p_base, target_rotation=target_R, mode="pose", restarts=4)
        q, _, _ = ik(chain, p_base, q0=q, mode="position", restarts=1)
        T = chain.fk(q)
        cos = float(np.clip(np.dot(T[:3, 2], R_base[:, 2]), -1.0, 1.0))
        cand = Reach(q, float(np.linalg.norm(T[:3, 3] - p_base)), math.degrees(math.acos(cos)))
        if best is None or (not best.ok, best.approach_err_deg + 1000 * best.pos_err_m) > \
                (not cand.ok, cand.approach_err_deg + 1000 * cand.pos_err_m):
            best = cand
        if best.ok:
            break
    return best


@dataclass
class ContactPose:
    i: int
    j: int
    p_cam: np.ndarray         # contact point, camera frame
    R_cam: np.ndarray         # tool orientation, camera frame
    pre_cam: np.ndarray       # standoff point along the normal, camera frame
    p_base: np.ndarray | None
    R_base: np.ndarray | None
    pre_base: np.ndarray | None


def contact_pose(tag, i, j, spacing_m, standoff_m, calib):
    p_tag = np.array([i * spacing_m, j * spacing_m, 0.0])
    p_cam = tag.R @ p_tag + tag.tvec
    R_cam = tag.R @ TOOL_FROM_TAG
    pre_cam = p_cam + tag.R[:, 2] * standoff_m
    if calib is None:
        return ContactPose(i, j, p_cam, R_cam, pre_cam, None, None, None)
    Rc, tc = calib
    return ContactPose(i, j, p_cam, R_cam, pre_cam, Rc @ p_cam + tc, Rc @ R_cam, Rc @ pre_cam + tc)


def _vec(v, digits=4):
    return "(" + ", ".join(f"{x:+.{digits}f}" for x in v) + ")"


def _pose_line(name, p, R):
    rpy = np.degrees(matrix_to_rpy(R))
    return (f"  {name:<7} xyz={_vec(p)} m  rpy={_vec(rpy, 1)} deg  "
            f"quat_xyzw={_vec(matrix_to_quat(R), 4)}")


def format_waypoint(order, cp, reach, standoff_m, joint_names):
    lines = [f"waypoint {order}  grid ({cp.i:+d},{cp.j:+d})"]
    lines.append(_pose_line("camera", cp.p_cam, cp.R_cam))
    if cp.p_base is None:
        lines.append("  base    (no camera->base calibration; run real.calibrate_transform)")
        return "\n".join(lines)
    lines.append(_pose_line("base", cp.p_base, cp.R_base))
    lines.append(f"  approach (tool +Z) base={_vec(cp.R_base[:, 2], 3)}   "
                 f"pre-contact {standoff_m * 1000:.0f} mm out: base={_vec(cp.pre_base)} m")
    if reach is not None:
        joints = ", ".join(f"{n}={math.degrees(a):+.1f}" for n, a in zip(joint_names, reach.q))
        if reach.ok:
            state = "reachable"
        elif reach.pos_err_m > REACH_POS_TOL_M:
            state = "NOT reachable (point out of the arm's workspace)"
        else:
            state = "NOT perpendicular (point reachable, approach angle is not)"
        lines.append(f"  IK {state}: pos err {reach.pos_err_m * 1000:.1f} mm, "
                     f"approach off perpendicular {reach.approach_err_deg:.1f} deg")
        lines.append(f"     q deg: {joints}")
    return "\n".join(lines)


def _pose_dict(p, R):
    return {
        "xyz_m": [float(x) for x in p],
        "R": np.asarray(R).tolist(),
        "rpy_deg": [float(x) for x in np.degrees(matrix_to_rpy(R))],
        "quat_xyzw": [float(x) for x in matrix_to_quat(R)],
    }


def waypoint_dict(order, cp, reach, joint_names):
    d = {
        "order": order,
        "grid_ij": [cp.i, cp.j],
        "camera": _pose_dict(cp.p_cam, cp.R_cam),
        "pre_contact_camera_xyz_m": [float(x) for x in cp.pre_cam],
        "base": None if cp.p_base is None else _pose_dict(cp.p_base, cp.R_base),
        "pre_contact_base_xyz_m": None if cp.pre_base is None else [float(x) for x in cp.pre_base],
        "ik": None,
    }
    if reach is not None:
        d["ik"] = {
            "reachable": reach.ok,
            "pos_err_m": reach.pos_err_m,
            "approach_err_deg": reach.approach_err_deg,
            "q_deg": {n: float(math.degrees(a)) for n, a in zip(joint_names, reach.q)},
        }
    return d


def _text(frame, s, org, color, scale=0.55):
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _poly(uv, w, h):
    """Pixel polyline, or None if it is off-screen or not finite."""
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if uv.shape[0] < 2 or not np.isfinite(uv).all():
        return None
    if np.any(np.abs(uv) > 20000):
        return None
    near = (
        (uv[:, 0] > -2 * w) & (uv[:, 0] < 3 * w)
        & (uv[:, 1] > -2 * h) & (uv[:, 1] < 3 * h)
    )
    if int(near.sum()) < 2:
        return None
    return np.round(uv).astype(np.int32).reshape(-1, 1, 2)


def _in_frame(uv, w, h, margin=4):
    return np.isfinite(uv).all() and margin <= uv[0] < w - margin and margin <= uv[1] < h - margin


def draw_tags(frame, poses, selected_id):
    for pose in poses:
        color = (0, 255, 0) if pose.id == selected_id else (0, 140, 255)
        poly = np.round(pose.corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [poly], True, color, 2, cv2.LINE_AA)
        if pose.id != selected_id:
            org = tuple(np.round(pose.corners[0]).astype(int))
            _text(frame, f"#{pose.id}", org, color, 0.6)


def draw_grid(frame, grid, waypoints):
    """`waypoints` is the ordered list of (i, j); they are numbered on screen."""
    h, w = frame.shape[:2]
    order = {ij: k + 1 for k, ij in enumerate(waypoints)}
    if grid.radius_m > 0:
        overlay = frame.copy()
        for pt in grid.points:
            poly = _poly(pt.circle_uv, w, h)
            if poly is None:
                continue
            color = _CYAN if (pt.i, pt.j) == (0, 0) else _AMBER
            cv2.fillPoly(overlay, [poly], color)
        frame[:] = cv2.addWeighted(overlay, 0.28, frame, 0.72, 0)

    for seg in grid.segments_uv:
        poly = _poly(seg, w, h)
        if poly is not None:
            cv2.polylines(frame, [poly], False, _MESH, 1, cv2.LINE_AA)

    label_all = _labels_fit(grid.points)
    for pt in grid.points:
        if not _in_frame(pt.uv, w, h, margin=0):
            continue
        c = (int(round(pt.uv[0])), int(round(pt.uv[1])))
        chosen = (pt.i, pt.j) in order
        poly = _poly(pt.circle_uv, w, h)
        if poly is not None:
            color = (0, 255, 0) if chosen else (_CYAN if (pt.i, pt.j) == (0, 0) else _AMBER)
            cv2.polylines(frame, [poly], True, color, 3 if chosen else 1, cv2.LINE_AA)
        cv2.circle(frame, c, 3, (255, 255, 255), -1, cv2.LINE_AA)
        if chosen:
            _text(frame, str(order[(pt.i, pt.j)]), (c[0] - 6, c[1] - 10), (0, 255, 0), 0.8)
        elif label_all or (pt.i, pt.j) == (0, 0):
            _text(frame, f"{pt.i},{pt.j}", (c[0] + 6, c[1] - 6), (255, 255, 255), 0.4)

    by_ij = {(pt.i, pt.j): pt.uv for pt in grid.points}
    path = [by_ij[ij] for ij in waypoints if ij in by_ij]
    for a, b in zip(path, path[1:]):
        poly = _poly([a, b], w, h)
        if poly is not None:
            cv2.polylines(frame, [poly], False, (0, 255, 0), 1, cv2.LINE_AA)

    origin = grid.axes_uv[0]
    for k, name in enumerate(_AXIS_NAMES):
        tip = grid.axes_uv[k + 1]
        if not (np.isfinite(origin).all() and np.isfinite(tip).all()):
            continue
        p0 = (int(round(origin[0])), int(round(origin[1])))
        p1 = (int(round(tip[0])), int(round(tip[1])))
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 8:
            continue
        cv2.arrowedLine(frame, p0, p1, _AXIS_COLORS[k], 2, cv2.LINE_AA, tipLength=0.2)
        _text(frame, name, (p1[0] + 4, p1[1] - 4), _AXIS_COLORS[k], 0.5)


def _labels_fit(points, min_px=26):
    origin = next((p.uv for p in points if (p.i, p.j) == (0, 0)), None)
    neighbor = next((p.uv for p in points if (p.i, p.j) == (1, 0)), None)
    if origin is None or neighbor is None:
        return True
    if not (np.isfinite(origin).all() and np.isfinite(neighbor).all()):
        return False
    return float(np.hypot(*(origin - neighbor))) >= min_px


def draw_hud(frame, pose, others, grid, fps, tag_size_mm, rows, want_id, calibrated):
    """`rows` is [(order, ContactPose, Reach or None)] for the waypoint list."""
    h, w = frame.shape[:2]
    if pose is None:
        seen = ", ".join(f"#{p.id}" for p in others) or "none"
        if want_id is None:
            head = f"tag36h11: none   (visible: {seen})"
        else:
            head = f"tag #{want_id} not visible   (visible: {seen})"
        _text(frame, head, (10, 28), (0, 0, 255), 0.6)
    else:
        t = pose.tvec
        normal = pose.R[:, 2]
        roll, pitch, yaw = (math.degrees(a) for a in matrix_to_rpy(pose.R))
        _text(frame,
              f"tag #{pose.id}   xyz=({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}) m   "
              f"reproj {pose.reproj_px:.2f}px",
              (10, 28), (0, 255, 0), 0.55)
        _text(frame,
              f"normal=({normal[0]:+.2f}, {normal[1]:+.2f}, {normal[2]:+.2f})   "
              f"rpy=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}) deg",
              (10, 52), (0, 255, 0), 0.55)
        n = int(round(math.sqrt(len(grid.points)))) if grid is not None else 0
        _text(frame,
              f"grid {n}x{n}   spacing {grid.spacing_m * 1000:.0f} mm   "
              f"radius {grid.radius_m * 1000:.0f} mm   "
              f"(i along +X, j along +Y)",
              (10, 76), (255, 255, 255), 0.5)
    y = 100 if pose is not None else 52
    frame_name = "base" if calibrated else "camera (not calibrated)"
    _text(frame, f"tag size {tag_size_mm:.0f} mm (black square)   waypoints in {frame_name} frame",
          (10, y), _AMBER, 0.5)
    max_rows = max(1, (h - y - 60) // 22)
    shown = rows if len(rows) <= max_rows else rows[-max_rows:]
    if len(shown) < len(rows):
        y += 22
        _text(frame, f"... {len(rows) - len(shown)} earlier waypoints", (10, y), (200, 200, 200), 0.5)
    for order, cp, reach in shown:
        y += 22
        p, R = (cp.p_base, cp.R_base) if calibrated else (cp.p_cam, cp.R_cam)
        rpy = np.degrees(matrix_to_rpy(R))
        line = f"{order}. ({cp.i:+d},{cp.j:+d})  xyz={_vec(p, 3)}  rpy={_vec(rpy, 0)}"
        color = (0, 255, 0)
        if reach is not None:
            line += f"  {'ok' if reach.ok else 'NO'} {reach.approach_err_deg:.0f}deg"
            color = (0, 255, 0) if reach.ok else (0, 0, 255)
        _text(frame, line, (10, y), color, 0.5)
    _text(frame, "click circle add/remove   u undo   c clear   p print   s save   q quit",
          (10, h - 12), (255, 255, 255), 0.5)
    _text(frame, f"{fps:4.1f} fps", (w - 100, 28), (255, 255, 255), 0.55)


def nearest_point(grid, x, y):
    best, best_d = None, None
    for pt in grid.points:
        if not np.isfinite(pt.uv).all():
            continue
        d = math.hypot(pt.uv[0] - x, pt.uv[1] - y)
        if best_d is None or d < best_d:
            best, best_d = pt, d
    if best is None:
        return None
    reach = 28.0
    finite = best.circle_uv[np.isfinite(best.circle_uv).all(axis=1)] if len(best.circle_uv) else None
    if finite is not None and len(finite):
        reach = max(reach, float(np.linalg.norm(finite - best.uv, axis=1).max()) * 1.05)
    return best if best_d <= reach else None


def start_color_pipeline(width, height, fps):
    modes = [(width, height, fps)] + [m for m in FALLBACK_MODES if m != (width, height, fps)]
    last = None
    for w, h, f in modes:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, f)
        try:
            profile = pipeline.start(config)
            return pipeline, profile
        except RuntimeError as e:
            last = e
            print(f"Mode {w}x{h} @ {f} fps not available: {e}")
    raise SystemExit(f"Could not start the camera. Is it plugged in? ({last})")


def _select(poses, tag_id):
    if not poses:
        return None
    if tag_id is None:
        return poses[0]
    for pose in poses:
        if pose.id == tag_id:
            return pose
    return None


def _clamp(value, lo, hi, what):
    v = int(round(value))
    if v < lo or v > hi:
        print(f"{what} {value:g} clamped to [{lo}, {hi}]")
    return min(max(v, lo), hi)


def main():
    p = argparse.ArgumentParser(description="Detect an AprilTag 36h11 and draw a contact grid in its plane")
    p.add_argument("--width", type=int, default=COLOR_MODE[0])
    p.add_argument("--height", type=int, default=COLOR_MODE[1])
    p.add_argument("--fps", type=int, default=COLOR_MODE[2])
    p.add_argument("--tag-size-mm", type=float, default=100.0,
                   help="outer side of the black square, millimeters")
    p.add_argument("--tag-id", type=int, default=None, help="only this tag id gets a grid; default is the largest")
    p.add_argument("--spacing-mm", type=float, default=None, help="grid spacing in the tag plane (default: one tag width)")
    p.add_argument("--radius-mm", type=float, default=None, help="acceptance-disk radius (default: 20%% of the tag)")
    p.add_argument("--half", type=int, default=2, help="grid points on each side of the tag; 2 -> 5x5")
    p.add_argument("--standoff-mm", type=float, default=30.0,
                   help="pre-contact point this far out along the tag normal")
    p.add_argument("--calib", default=CALIB_PATH, help="camera->base calibration JSON")
    p.add_argument("--out", default=WAYPOINTS_PATH, help="where s saves the waypoints")
    p.add_argument("--no-ik", action="store_true", help="skip the IK reachability check")
    p.add_argument("--print-hz", type=float, default=0.0,
                   help="periodic tag-pose print rate, 0 to disable (waypoints always print)")
    p.add_argument("--no-gui", action="store_true")
    args = p.parse_args()
    if args.tag_size_mm <= 0:
        raise SystemExit("--tag-size-mm must be positive")

    tag_size_m = args.tag_size_mm / 1000.0
    spacing0 = _clamp(args.tag_size_mm if args.spacing_mm is None else args.spacing_mm, 1, 300, "spacing")
    radius_default = max(5.0, round(0.2 * args.tag_size_mm))
    radius0 = _clamp(radius_default if args.radius_mm is None else args.radius_mm, 0, 100, "radius")
    half0 = _clamp(args.half, 0, 8, "half")

    pipeline, profile = start_color_pipeline(args.width, args.height, args.fps)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    hfov = math.degrees(2 * math.atan(intr.width / (2 * intr.fx)))
    vfov = math.degrees(2 * math.atan(intr.height / (2 * intr.fy)))
    print(f"Streaming {intr.width}x{intr.height}  FOV {hfov:.1f} x {vfov:.1f} deg  "
          f"fx={intr.fx:.1f} fy={intr.fy:.1f}  distortion={intr.model}")
    print(f"Tag size {args.tag_size_mm:.1f} mm (outer edge of the black square). "
          f"Distances scale with this; pass --tag-size-mm if the print is different.")
    print("Spacing and radius are millimeters in the tag plane. "
          "Blue axis is the tag normal; every grid point uses the tag orientation.")

    detector = AprilTagDetector(tag_size_m)
    standoff_m = args.standoff_mm / 1000.0
    calib = load_calibration(args.calib)
    if calib is None:
        print(f"No calibration at {args.calib}: waypoints are in the camera frame only.")
    else:
        print(f"Calibration {args.calib}: waypoints also in the robot base frame.")
    chain = Chain() if calib is not None and not args.no_ik else None

    state = {"click": None}
    waypoints = []      # ordered (i, j)
    reach_cache = {}    # (i, j, spacing_mm) -> Reach, computed when the waypoint is added
    last_pose = None    # most recent tag pose, so waypoints survive a brief loss of the tag

    def reach_for(cp, spacing_m, refresh=False):
        if chain is None or cp.p_base is None:
            return None
        key = (cp.i, cp.j, round(spacing_m * 1000))
        if refresh or key not in reach_cache:
            reach_cache[key] = check_reach(chain, cp.p_base, cp.R_base)
        return reach_cache[key]

    def current_rows(spacing_m, refresh=False):
        if last_pose is None:
            return []
        rows = []
        for k, (i, j) in enumerate(waypoints):
            cp = contact_pose(last_pose, i, j, spacing_m, standoff_m, calib)
            rows.append((k + 1, cp, reach_for(cp, spacing_m, refresh)))
        return rows

    def print_rows(rows):
        if not rows:
            print("no waypoints selected")
        for order, cp, reach in rows:
            print(format_waypoint(order, cp, reach, standoff_m, chain.names if chain else []))

    def save(rows, spacing_m, radius_m):
        joint_names = chain.names if chain else []
        doc = {
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tag_id": last_pose.id,
            "tag_size_m": tag_size_m,
            "spacing_m": spacing_m,
            "radius_m": radius_m,
            "standoff_m": standoff_m,
            "tip_link": "gripper_frame_link",
            "tool_frame": "+Z = approach into the surface (-tag normal), +X = tag +X",
            "calibration": args.calib if calib is not None else None,
            "tag_pose_camera": _pose_dict(last_pose.tvec, last_pose.R),
            "waypoints": [waypoint_dict(order, cp, reach, joint_names) for order, cp, reach in rows],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(doc, f, indent=2)
        print(f"saved {len(rows)} waypoints to {args.out}")

    if not args.no_gui:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WIN, intr.width, intr.height)
        cv2.createTrackbar("spacing mm", WIN, spacing0, 300, lambda v: None)
        cv2.createTrackbar("radius mm", WIN, radius0, 100, lambda v: None)
        cv2.createTrackbar("grid half", WIN, half0, 8, lambda v: None)

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["click"] = (x, y)

        cv2.setMouseCallback(WIN, on_mouse)

    fps, t_prev, t_print = 0.0, time.time(), 0.0
    try:
        while True:
            frames = pipeline.wait_for_frames(5000)
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            if args.no_gui:
                spacing_m, radius_m, half = spacing0 / 1000.0, radius0 / 1000.0, half0
            else:
                spacing_m = max(cv2.getTrackbarPos("spacing mm", WIN), 1) / 1000.0
                radius_m = cv2.getTrackbarPos("radius mm", WIN) / 1000.0
                half = cv2.getTrackbarPos("grid half", WIN)

            poses = detector.detect(color, intr)
            pose = _select(poses, args.tag_id)
            grid = None if pose is None else build_grid(pose, spacing_m, radius_m, half, intr, tag_size_m)
            if pose is not None:
                last_pose = pose

            click = state["click"]
            state["click"] = None
            if click is not None and grid is not None:
                hit = nearest_point(grid, *click)
                if hit is not None and (hit.i, hit.j) in waypoints:
                    waypoints.remove((hit.i, hit.j))
                    print(f"removed ({hit.i:+d},{hit.j:+d}); {len(waypoints)} waypoints left")
                elif hit is not None:
                    waypoints.append((hit.i, hit.j))
                    cp = contact_pose(pose, hit.i, hit.j, spacing_m, standoff_m, calib)
                    reach = reach_for(cp, spacing_m, refresh=True)
                    print(format_waypoint(len(waypoints), cp, reach, standoff_m,
                                          chain.names if chain else []))

            if args.print_hz > 0 and now - t_print >= 1.0 / args.print_hz:
                t_print = now
                if pose is None:
                    seen = [p.id for p in poses] or "none"
                    want = "" if args.tag_id is None else f" (waiting for #{args.tag_id})"
                    print(f"no tag{want}  visible: {seen}")
                else:
                    normal = pose.R[:, 2]
                    roll, pitch, yaw = (math.degrees(a) for a in matrix_to_rpy(pose.R))
                    print(f"#{pose.id}  xyz=({pose.tvec[0]:+.3f}, {pose.tvec[1]:+.3f}, {pose.tvec[2]:+.3f}) m  "
                          f"normal=({normal[0]:+.2f}, {normal[1]:+.2f}, {normal[2]:+.2f})  "
                          f"rpy=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}) deg  "
                          f"grid={2 * half + 1}x{2 * half + 1}  spacing={spacing_m * 1000:.0f} mm")

            if args.no_gui:
                continue
            if grid is not None:
                draw_grid(color, grid, waypoints)
            # Tag outline last, so the mesh does not hide which marker owns the grid.
            draw_tags(color, poses, None if pose is None else pose.id)
            draw_hud(color, pose, poses, grid, fps, args.tag_size_mm, current_rows(spacing_m),
                     args.tag_id, calib is not None)
            cv2.imshow(WIN, color)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("u") and waypoints:
                i, j = waypoints.pop()
                print(f"undid ({i:+d},{j:+d}); {len(waypoints)} waypoints left")
            elif key == ord("c"):
                waypoints.clear()
                print("cleared all waypoints")
            elif key in (ord("p"), ord("s")):
                if pose is None:
                    print("tag not visible: using its last seen pose")
                rows = current_rows(spacing_m, refresh=True)
                print_rows(rows)
                if key == ord("s") and rows:
                    save(rows, spacing_m, radius_m)
                elif key == ord("s"):
                    print("nothing to save: click circles to add waypoints first")
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
