"""RealSense stream settings shared by real/collect_calibration_data.py and
real/visual_servo.py.

Both scripts must see the camera the same way: the camera->robot calibration
is fit on points detected with these settings, so servoing with different
ones silently degrades accuracy. Recalibrate after changing anything here.
"""

import os

import pyrealsense2 as rs

# The arm's camera is the D435 above the arm. The drone also carries a D456 that
# belongs to VIO, and without a serial librealsense opens whichever camera
# enumerates first (the D456). Override with ARM_CAMERA_SERIAL for another D435.
CAMERA_SERIAL = os.environ.get("ARM_CAMERA_SERIAL", "819112073090")
VIO_CAMERA_SERIAL = "333422300181"

if CAMERA_SERIAL == VIO_CAMERA_SERIAL:
    raise RuntimeError(
        f"RealSense {VIO_CAMERA_SERIAL} is reserved exclusively for VIO; "
        "connect/configure the arm's separate shoulder camera"
    )

# Full-FOV 16:9 color for sharper circle centers; 848x480 depth is the D435's best
# depth mode (1280x720 depth pushes Min-Z out to ~28 cm, too far for near targets).
COLOR_MODE = (1280, 720, 30)
DEPTH_MODE = (848, 480, 30)

# RedCircleDetector's pixel defaults assume ~615 px focal length; 1280x720 color
# is ~920 px, so lengths scale by 1.5 and areas by 2.25.
DETECTOR_KWARGS = dict(min_area=675.0, min_radius=30.0, consistency_px=90.0)


def start_camera():
    """Start color + depth streams, with depth to be aligned to color.

    Returns (pipeline, align, intrinsics, depth_scale). `intrinsics` are the
    color stream's, which match depth frames after `align.process`.
    """
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(CAMERA_SERIAL)
    config.enable_stream(rs.stream.color, *COLOR_MODE[:2], rs.format.bgr8, COLOR_MODE[2])
    config.enable_stream(rs.stream.depth, *DEPTH_MODE[:2], rs.format.z16, DEPTH_MODE[2])
    profile = pipeline.start(config)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color)
    return pipeline, align, intr, depth_scale
