"""The target wall the visual servo works on: its layout (calibration/wall_board.json,
python -m tools.make_tag_board --wall) and its pose from the tags in view.

Layout: "tags": [{"id", "xyz_m", "sheet"}, ...] -- tag36h11 tags of one size
(tag_size_m), all upright in the wall's plane -- and "circles": [{"name", "i", "j",
"xyz_m"}, ...]. Wall frame: origin at the 2 x 2 sheets' seam cross, +X right,
+Y up, +Z out of the paper; meters, as printed. (The A4 board the calibration is
collected on has its own code: real/collect_tag_calibration.py.)
"""

import numpy as np

from so101.apriltag_grid import distorted_to_pinhole, estimate_pose, tag_object_corners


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
