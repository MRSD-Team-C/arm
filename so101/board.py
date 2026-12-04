"""The target wall the visual servo works on: its layout (calibration/wall_board.json,
python -m tools.make_tag_board --wall) and its pose from the tags in view.

Layout: "tags": [{"id", "xyz_m", "sheet"}, ...] -- tag36h11 tags of one size
(tag_size_m), all upright in the wall's plane -- and "circles": [{"name", "i", "j",
"xyz_m"}, ...]. Wall frame: origin at the 2 x 2 sheets' seam cross, +X right,
+Y up, +Z out of the paper; meters, as printed. (The A4 board the calibration is
collected on has its own code: real/collect_tag_calibration.py.)
"""

import math
from dataclasses import dataclass

import numpy as np

from so101.apriltags import distorted_to_pinhole, estimate_pose, tag_object_corners


def tag_corners(board):
    """Each tag's corners in the wall frame, by id (detector order: TL, TR, BR, BL)."""
    if "tags" not in board:
        raise ValueError("not a target-wall layout (no 'tags'): make it with python -m tools.make_tag_board --wall")
    c = tag_object_corners(board["tag_size_m"])
    return {int(t["id"]): c + np.array(t["xyz_m"], dtype=float) for t in board["tags"]}


def board_pose(detections, corners, intr, K):
    """(R, t, reproj_px, ids): wall -> camera, from every visible tag of the wall (one PnP
    on all their corners at their printed positions), or None."""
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


def tags_center(corners, ids):
    """Mean center (wall frame) of the tags `ids`: where a pose from those tags is the most
    accurate. A tilt error moves a wall point by the tilt times its distance from there,
    so the far parts of the wall (and its origin) are the least certain."""
    return np.mean([corners[i].mean(axis=0) for i in ids], axis=0)


# The board pose over time: PoseFilter smooths it and drops single-frame jumps.

@dataclass
class TagFrame:
    """Reference-tag frame in the robot base frame: x_base = R @ x_tag + t."""
    R: np.ndarray
    t: np.ndarray

    @property
    def normal(self):
        """Surface normal, out of the printed face (toward the camera)."""
        return self.R[:, 2]

    def point(self, i, j, spacing_m):
        return self.R @ np.array([i * spacing_m, j * spacing_m, 0.0]) + self.t


def _rot_angle(Ra, Rb):
    return math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0)))


def _orthonormal(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


class PoseFilter:
    """EMA on the tag frame (position, and rotation re-orthonormalized), with
    single-frame outliers rejected: a pose that jumps more than max_jump_m /
    max_jump_deg is ignored until it has persisted for accept_frames."""

    def __init__(self, smoothing=0.3, max_jump_m=0.05, max_jump_deg=20.0, accept_frames=5):
        self.alpha = smoothing
        self.max_jump_m, self.max_jump = max_jump_m, math.radians(max_jump_deg)
        self.accept_frames = accept_frames
        self.frame = None
        self._jumps = 0

    def reset(self):
        self.frame, self._jumps = None, 0

    def update(self, R, t):
        if self.frame is None:
            self.frame = TagFrame(np.array(R, float), np.array(t, float))
            return self.frame
        f = self.frame
        if (np.linalg.norm(t - f.t) > self.max_jump_m or _rot_angle(f.R, R) > self.max_jump):
            self._jumps += 1
            if self._jumps < self.accept_frames:
                return f
            self.frame, self._jumps = TagFrame(np.array(R, float), np.array(t, float)), 0
            return self.frame
        self._jumps = 0
        a = self.alpha
        self.frame = TagFrame(_orthonormal((1 - a) * f.R + a * R), (1 - a) * f.t + a * t)
        return self.frame
