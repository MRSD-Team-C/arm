"""AprilTag 36h11 detection and pose for the RealSense color stream (OpenCV's ArUco
module): AprilTagDetector finds the tags in an image and solves each one's pose;
camera_matrix / distorted_to_pinhole / project_points convert between RealSense
pixels and the pinhole model the poses are solved in.

Tag frame, meters, origin at the tag center: +X left -> right edge of an upright
tag, +Y bottom -> top edge, +Z out of the tag toward the camera. The tag size is
the outer side of the black square.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs


# Detector corner order: top-left, top-right, bottom-right, bottom-left
# of an upright tag. +X is to the right, +Y is up, +Z is out of the tag.
_CORNER_SIGNS = np.array([
    [-1.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
], dtype=np.float64)


@dataclass
class TagPose:
    id: int
    corners: np.ndarray       # (4, 2) detected pixels
    rvec: np.ndarray          # Rodrigues, tag -> camera
    tvec: np.ndarray          # tag origin in the camera frame, meters
    R: np.ndarray             # 3x3, tag -> camera
    reproj_px: float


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
