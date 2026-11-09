"""
AprilTag 36h11 detector that anchors a planar grid of contact points.

Two tags on the same flat target localize it. The reference tag's pose is
the 6D frame of the grid (position and orientation in the camera frame), and
a square lattice in that plane is projected into the color image. Every grid
point inherits the reference orientation, so the gripper can approach it
along the tag normal.

The aux tag keeps the grid alive and steadier. Its offset in the reference
frame is learned while both tags are visible and saved to --pair-file, so
later runs start with it. Then:
  both visible  pose solved from all 8 corners (steadier than one small tag)
  one visible   pose from that tag alone (through the offset for the aux)
  none visible  last pose held for --hold-s, drawn gray
Both tags must lie flat on the same board; the offset is constrained to
that plane. If a tag is moved on the board the joint fit stops matching
and the offset is relearned automatically.

Reference tag frame, meters, origin at the tag center:
  +X  left edge -> right edge of an upright tag
  +Y  bottom edge -> top edge
  +Z  out of the tag, toward the camera when the printed face is visible.
      This is the surface normal for perpendicular contact.
Grid point (i, j) is at (i * spacing, j * spacing, 0) in that frame.
Its camera position is R @ p + t, and its orientation is R.

`--tag-size-mm` is the outer side of the black square, the same for both
tags. Pose distances scale with it. Spacing and radius are millimeters in
the tag plane.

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
  python -m so101.apriltag_grid --ref-id 0 --aux-id 1
  python -m so101.apriltag_grid --relearn            # after moving a tag on the board
  python -m so101.apriltag_grid --spacing-mm 40 --radius-mm 8 --standoff-mm 30 --no-ik
"""

import argparse
import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs

from so101.camera_config import CAMERA_SERIAL, COLOR_MODE
from so101.ik import Chain, ik_approach

CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
CALIB_PATH = os.path.join(CALIB_DIR, "camera_robot_calibration.json")
WAYPOINTS_PATH = os.path.join(CALIB_DIR, "grid_waypoints.json")
PAIR_PATH = os.path.join(CALIB_DIR, "tag_pair.json")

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
_MAGENTA = (255, 0, 255)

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
        # Find quads on a half-size image: at full 1280x720 the AprilTag quad search
        # takes ~70 ms per frame on a laptop and more on the Jetson, capping tag_servo
        # at 5-10 fps; decimated it is ~17 ms. A 14 mm tag at 30 cm is still ~22 px
        # across after decimation.
        params.aprilTagQuadDecimate = 2.0
        self._detector = cv2.aruco.ArucoDetector(dictionary, params)
        self._obj = tag_object_corners(self.tag_size_m)

    def detect(self, bgr, intr, roi=None, pose=True):
        """TagPose for every visible tag, largest first. Drops a tag if pose fails.
        roi=(x0, y0, x1, y1): search only that part of the image. Its corner is moved
        to a multiple of 4 so the quad decimation samples the same pixels as a full
        search: the corners then match it (an odd offset moved them by ~1 px).
        pose=False: ids and corners only (rvec, tvec, R None, reproj_px nan), for a
        caller that solves one pose from all the tags (so101.board.board_pose)."""
        x0, y0 = (0, 0) if roi is None else (roi[0] // 4 * 4, roi[1] // 4 * 4)
        img = bgr if roi is None else bgr[y0:roi[3], x0:roi[2]]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return []
        K = camera_matrix(intr)
        found = []
        for corner, tag_id in zip(corners, ids.flatten()):
            px = np.asarray(corner, dtype=np.float64).reshape(4, 2) + (x0, y0)
            if not pose:
                found.append(TagPose(int(tag_id), px, None, None, None, float("nan")))
                continue
            tag_pose = estimate_pose(self._obj, distorted_to_pinhole(intr, px), K)
            if tag_pose is None:
                continue
            rvec, tvec, R, err = tag_pose
            found.append(TagPose(int(tag_id), px, rvec, tvec, R, err))
        found.sort(key=lambda p: -_quad_area(p.corners))
        return found


def _planar_offset(ref, aux):
    """Aux tag pose in the reference tag frame, flattened onto the tag plane: (x, y, yaw)."""
    R = ref.R.T @ aux.R
    t = ref.R.T @ (aux.tvec - ref.tvec)
    return float(t[0]), float(t[1]), math.atan2(R[1, 0], R[0, 0])


def _offset_transform(offset):
    x, y, yaw = offset
    return _rot_z(yaw), np.array([x, y, 0.0])


@dataclass
class Localization:
    pose: TagPose | None      # reference-tag frame in the camera frame
    source: str               # both | ref | aux | single | held | none
    age_s: float = 0.0        # seconds since a tag was last seen, for "held"


class TagPairLocalizer:
    """Reference-tag pose from two coplanar tags on the same target.

    The grid lives in the reference tag's frame. The aux tag's offset in that
    frame is learned while both are visible (median over recent frames,
    flattened onto the tag plane), and then:
      both visible  one pose solved from all 8 corners (steadier than one tag)
      ref only      the ref tag's own pose
      aux only      the aux pose carried back through the learned offset
      neither       the last pose, held for hold_s
    """

    MIN_SAMPLES = 15
    MAX_NORMAL_DIFF_DEG = 25.0
    MAX_SAMPLE_REPROJ_PX = 2.0
    BAD_FRAMES_TO_RELEARN = 15

    def __init__(self, tag_size_m, intr, ref_id=None, aux_id=None, hold_s=1.0,
                 max_joint_reproj_px=2.5, pair_path=None):
        self.tag_size_m = float(tag_size_m)
        self.intr = intr
        self.K = camera_matrix(intr)
        self.ref_id, self.aux_id = ref_id, aux_id
        self.hold_s = hold_s
        self.max_joint_reproj_px = max_joint_reproj_px
        self.pair_path = pair_path
        self.offset = None                # (x, y, yaw) of aux in the ref frame
        self._obj = tag_object_corners(self.tag_size_m)
        self._samples = deque(maxlen=120)
        self._bad = 0
        self._last, self._last_t = None, None
        self._saved_offset = None
        if pair_path:
            self._load(pair_path)

    def _load(self, path):
        try:
            with open(path) as f:
                doc = json.load(f)
        except FileNotFoundError:
            return
        if abs(doc.get("tag_size_m", -1) - self.tag_size_m) > 1e-6:
            print(f"ignoring {path}: saved for a {doc.get('tag_size_m', 0) * 1000:g} mm tag")
            return
        if (self.ref_id not in (None, doc["ref_id"])) or (self.aux_id not in (None, doc["aux_id"])):
            print(f"ignoring {path}: saved for ref #{doc['ref_id']} / aux #{doc['aux_id']}")
            return
        o = doc["aux_in_ref"]
        self.ref_id, self.aux_id = doc["ref_id"], doc["aux_id"]
        self.offset = (o["x_m"], o["y_m"], math.radians(o["yaw_deg"]))
        self._saved_offset = self.offset
        print(f"loaded tag pair from {path}: ref #{self.ref_id}, aux #{self.aux_id} at "
              f"({o['x_m'] * 1000:+.1f}, {o['y_m'] * 1000:+.1f}) mm, yaw {o['yaw_deg']:+.1f} deg")

    def save(self):
        if not self.pair_path or self.offset is None or self.offset == self._saved_offset:
            return
        x, y, yaw = self.offset
        doc = {
            "ref_id": self.ref_id,
            "aux_id": self.aux_id,
            "tag_size_m": self.tag_size_m,
            "aux_in_ref": {"x_m": x, "y_m": y, "yaw_deg": math.degrees(yaw)},
            "samples": len(self._samples),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        os.makedirs(os.path.dirname(os.path.abspath(self.pair_path)), exist_ok=True)
        with open(self.pair_path, "w") as f:
            json.dump(doc, f, indent=2)
        self._saved_offset = self.offset
        print(f"saved tag pair offset to {self.pair_path}")

    def _assign(self, ids):
        if self.ref_id is not None and self.aux_id is not None:
            return
        if self.ref_id is None and self.aux_id is None:
            if len(ids) >= 2:
                self.ref_id, self.aux_id = ids[0], ids[1]
                print(f"tag pair: ref #{self.ref_id} (grid frame), aux #{self.aux_id}. "
                      f"Pass --ref-id/--aux-id to choose explicitly.")
            return
        known = self.ref_id if self.ref_id is not None else self.aux_id
        others = [i for i in ids if i != known]
        if others:
            if self.ref_id is None:
                self.ref_id = others[0]
            else:
                self.aux_id = others[0]
            print(f"tag pair: ref #{self.ref_id} (grid frame), aux #{self.aux_id}")

    def _learn(self, ref, aux):
        if max(ref.reproj_px, aux.reproj_px) > self.MAX_SAMPLE_REPROJ_PX:
            return
        cos = float(np.clip(np.dot(ref.R[:, 2], aux.R[:, 2]), -1.0, 1.0))
        if math.degrees(math.acos(cos)) > self.MAX_NORMAL_DIFF_DEG:
            return
        self._samples.append(_planar_offset(ref, aux))
        if len(self._samples) < self.MIN_SAMPLES:
            return
        s = np.array(self._samples)
        yaw0 = math.atan2(np.sin(s[:, 2]).mean(), np.cos(s[:, 2]).mean())
        dyaw = np.angle(np.exp(1j * (s[:, 2] - yaw0)))
        first = self.offset is None
        self.offset = (float(np.median(s[:, 0])), float(np.median(s[:, 1])),
                       yaw0 + float(np.median(dyaw)))
        if first:
            x, y, yaw = self.offset
            print(f"learned aux #{self.aux_id} in ref #{self.ref_id} frame: "
                  f"({x * 1000:+.1f}, {y * 1000:+.1f}) mm, yaw {math.degrees(yaw):+.1f} deg")
            self.save()

    def _joint(self, ref, aux):
        R_off, t_off = _offset_transform(self.offset)
        obj = np.vstack([self._obj, (R_off @ self._obj.T).T + t_off])
        px = np.vstack([ref.corners, aux.corners])
        res = estimate_pose(obj, distorted_to_pinhole(self.intr, px), self.K)
        if res is None:
            return None
        rvec, tvec, R, err = res
        return TagPose(self.ref_id, ref.corners, rvec, tvec, R, err)

    def _from_aux(self, aux):
        R_off, t_off = _offset_transform(self.offset)
        R = aux.R @ R_off.T
        t = aux.tvec - R @ t_off
        rvec = cv2.Rodrigues(R)[0].reshape(3)
        corners = project_points(self.intr, (R @ self._obj.T).T + t)
        return TagPose(self.ref_id, corners, rvec, t, R, aux.reproj_px)

    def update(self, poses, now=None):
        now = time.time() if now is None else now
        by_id = {p.id: p for p in poses}
        self._assign(sorted(by_id))

        if self.ref_id is None or self.aux_id is None:
            pose = by_id.get(self.ref_id) if self.ref_id is not None else (poses[0] if poses else None)
            return self._result(pose, "single", now)

        ref, aux = by_id.get(self.ref_id), by_id.get(self.aux_id)
        if ref is not None and aux is not None:
            self._learn(ref, aux)

        pose, source = None, "none"
        if ref is not None and aux is not None and self.offset is not None:
            pose, source = self._joint(ref, aux), "both"
            if pose is None or pose.reproj_px > self.max_joint_reproj_px:
                self._bad += 1
                if self._bad >= self.BAD_FRAMES_TO_RELEARN:
                    print("tags no longer match the learned offset (did one move?): relearning")
                    self.offset, self._bad = None, 0
                    self._samples.clear()
                pose, source = ref, "ref"
            else:
                self._bad = 0
        elif ref is not None:
            pose, source = ref, "ref"
        elif aux is not None and self.offset is not None:
            pose, source = self._from_aux(aux), "aux"
        return self._result(pose, source, now)

    def _result(self, pose, source, now):
        if pose is not None:
            self._last, self._last_t = pose, now
            return Localization(pose, source)
        if self._last is not None and now - self._last_t <= self.hold_s:
            return Localization(self._last, "held", now - self._last_t)
        return Localization(None, "none")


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


def check_reach(chain, p_base, R_base):
    """IK for this contact pose: the point exactly, the tool +Z as close to the
    approach direction as the arm allows. Rotation about the approach axis does
    not matter for contact and is left free."""
    q, _, err, angle = ik_approach(chain, p_base, R_base[:, 2], restarts=6)
    return Reach(q, err, math.degrees(angle))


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


def draw_tags(frame, poses, selected_id, aux_id=None, estimated=None):
    """Outline detected tags: reference green, aux cyan, others orange.

    `estimated` is a reference TagPose that was not detected this frame
    (carried from the aux tag or held); its outline is drawn gray.
    """
    h, w = frame.shape[:2]
    if estimated is not None:
        poly = _poly(estimated.corners, w, h)
        if poly is not None:
            cv2.polylines(frame, [poly], True, (160, 160, 160), 2, cv2.LINE_AA)
            org = tuple(poly[0, 0])
            _text(frame, f"ref #{estimated.id} (hidden)", (int(org[0]), int(org[1]) - 6), (200, 200, 200), 0.5)
    for pose in poses:
        if pose.id == selected_id:
            color, label = (0, 255, 0), f"ref #{pose.id}"
        elif pose.id == aux_id:
            color, label = _CYAN, f"aux #{pose.id}"
        else:
            color, label = (0, 140, 255), f"#{pose.id}"
        poly = np.round(pose.corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [poly], True, color, 2, cv2.LINE_AA)
        org = tuple(np.round(pose.corners[0]).astype(int))
        _text(frame, label, (int(org[0]), int(org[1]) - 6), color, 0.5)


def draw_grid(frame, grid, waypoints, labels=None, active=None):
    """`waypoints` is the ordered list of (i, j); they are numbered on screen in
    that order, or with labels[(i, j)] if given. `active` (i, j) is drawn magenta."""
    h, w = frame.shape[:2]
    order = labels if labels is not None else {ij: k + 1 for k, ij in enumerate(waypoints)}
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
        mark = _MAGENTA if (pt.i, pt.j) == active else (0, 255, 0)
        poly = _poly(pt.circle_uv, w, h)
        if poly is not None:
            color = mark if chosen else (_CYAN if (pt.i, pt.j) == (0, 0) else _AMBER)
            cv2.polylines(frame, [poly], True, color, 3 if chosen else 1, cv2.LINE_AA)
        cv2.circle(frame, c, 3, (255, 255, 255), -1, cv2.LINE_AA)
        if chosen:
            _text(frame, str(order[(pt.i, pt.j)]), (c[0] - 6, c[1] - 10), mark, 0.8)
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


_SOURCE_TEXT = {
    "both": ("both tags", (0, 255, 0)),
    "ref": ("ref tag only", (0, 220, 255)),
    "aux": ("aux tag only", (0, 220, 255)),
    "single": ("one tag, pair not set up", (0, 220, 255)),
    "held": ("tags hidden, holding last pose", (160, 160, 160)),
}


def draw_hud(frame, pose, others, grid, fps, tag_size_mm, rows, status, calibrated):
    """`rows` is [(order, ContactPose, Reach or None)] for the waypoint list.
    `status` is a Localization.source key, or a message to show when pose is None.
    """
    h, w = frame.shape[:2]
    if pose is None:
        seen = ", ".join(f"#{p.id}" for p in others) or "none"
        _text(frame, f"{status}   (visible: {seen})", (10, 28), (0, 0, 255), 0.6)
    else:
        t = pose.tvec
        normal = pose.R[:, 2]
        roll, pitch, yaw = (math.degrees(a) for a in matrix_to_rpy(pose.R))
        label, color = _SOURCE_TEXT.get(status, (status, (0, 255, 0)))
        _text(frame,
              f"ref #{pose.id} [{label}]   xyz=({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f}) m   "
              f"reproj {pose.reproj_px:.2f}px",
              (10, 28), color, 0.55)
        _text(frame,
              f"normal=({normal[0]:+.2f}, {normal[1]:+.2f}, {normal[2]:+.2f})   "
              f"rpy=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}) deg",
              (10, 52), color, 0.55)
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
        config.enable_device(CAMERA_SERIAL)
        config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, f)
        try:
            profile = pipeline.start(config)
            return pipeline, profile
        except RuntimeError as e:
            last = e
            print(f"Mode {w}x{h} @ {f} fps not available: {e}")
    raise SystemExit(f"Could not start the camera. Is it plugged in? ({last})")


def _no_pose_message(localizer):
    if localizer.ref_id is None:
        return "no tag36h11 tags in view"
    if localizer.offset is None:
        return f"ref #{localizer.ref_id} hidden; aux cannot stand in until both are seen together"
    return f"ref #{localizer.ref_id} and aux #{localizer.aux_id} both hidden"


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
    p.add_argument("--tag-size-mm", type=float, default=14.0,
                   help="outer side of the black square, millimeters (both tags)")
    p.add_argument("--ref-id", type=int, default=None,
                   help="tag whose frame holds the grid (default: lower id of the first pair seen)")
    p.add_argument("--aux-id", type=int, default=None, help="second tag, used to steady and back up the ref")
    p.add_argument("--pair-file", default=PAIR_PATH, help="learned aux-in-ref offset, loaded at start")
    p.add_argument("--relearn", action="store_true", help="ignore --pair-file and learn the offset again")
    p.add_argument("--hold-s", type=float, default=1.0,
                   help="keep the grid this long after both tags disappear")
    p.add_argument("--spacing-mm", type=float, default=50.0, help="grid spacing in the tag plane")
    p.add_argument("--radius-mm", type=float, default=10.0, help="acceptance-disk radius")
    p.add_argument("--half", type=int, default=2, help="grid points on each side of the ref tag; 2 -> 5x5")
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
    spacing0 = _clamp(args.spacing_mm, 1, 300, "spacing")
    radius0 = _clamp(args.radius_mm, 0, 100, "radius")
    half0 = _clamp(args.half, 0, 8, "half")
    if args.ref_id is not None and args.ref_id == args.aux_id:
        raise SystemExit("--ref-id and --aux-id must differ")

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
    localizer = TagPairLocalizer(tag_size_m, intr, args.ref_id, args.aux_id, args.hold_s,
                                 pair_path=None if args.relearn else args.pair_file)
    if args.relearn:
        localizer.pair_path = args.pair_file
    if localizer.offset is None:
        print("Show both tags together for about a second to learn their offset.")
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
            "aux_tag_id": localizer.aux_id,
            "aux_in_ref": None if localizer.offset is None else {
                "x_m": localizer.offset[0], "y_m": localizer.offset[1],
                "yaw_deg": math.degrees(localizer.offset[2])},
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
            loc = localizer.update(poses, now)
            pose = loc.pose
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
                    print(f"{_no_pose_message(localizer)}  visible: {seen}")
                else:
                    normal = pose.R[:, 2]
                    roll, pitch, yaw = (math.degrees(a) for a in matrix_to_rpy(pose.R))
                    print(f"ref #{pose.id} [{loc.source}]  "
                          f"xyz=({pose.tvec[0]:+.3f}, {pose.tvec[1]:+.3f}, {pose.tvec[2]:+.3f}) m  "
                          f"normal=({normal[0]:+.2f}, {normal[1]:+.2f}, {normal[2]:+.2f})  "
                          f"rpy=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}) deg  "
                          f"grid={2 * half + 1}x{2 * half + 1}  spacing={spacing_m * 1000:.0f} mm")

            if args.no_gui:
                continue
            if grid is not None:
                draw_grid(color, grid, waypoints)
            # Tag outline last, so the mesh does not hide which marker owns the grid.
            estimated = pose if loc.source in ("aux", "held") else None
            draw_tags(color, poses, localizer.ref_id, localizer.aux_id, estimated)
            status = loc.source if pose is not None else _no_pose_message(localizer)
            draw_hud(color, pose, poses, grid, fps, args.tag_size_mm, current_rows(spacing_m),
                     status, calib is not None)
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
        localizer.save()
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
