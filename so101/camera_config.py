"""RealSense stream settings shared by the camera scripts (start_camera).

They must see the camera the same way: the camera->robot calibration is fit on
points detected with these settings, so servoing with different ones silently
degrades accuracy. Recalibrate after changing the stream modes. The color
exposure changes brightness and blur only, not the geometry: the visual servo
runs with a fixed short one (COLOR_EXPOSURE, COLOR_GAIN), everything else (the
calibration) with the camera's auto exposure.
"""

import os
import time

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

# Color exposure: auto by default. Fixed and short, it fights motion blur: the camera
# rides on the drone, and the blur of a long auto exposure (indoors often 15-30 ms)
# smears the tags' bits. The blur is the image speed times the exposure: at 30 deg/s
# (~480 px/s) 20 ms is ~10 px, a whole
# module of a 50 mm tag at 0.4 m; 5 ms is ~2.4 px. The gain makes up for the light, and
# its noise matters far less to the tags than blur does. Depth is not affected (other
# sensor). ARM_COLOR_EXPOSURE is in the color sensor's unit, 0.1 ms on the D435's RGB
# camera (UVC; checked 2026-11-09: 500 drops it to 20 fps, 1000 to 10), so 50 = 5 ms;
# "auto" for the camera's auto exposure. ARM_COLOR_GAIN: the gain with a fixed exposure
# (D435 RGB: 0-128, default 64). In good indoor light 50 / 128 gave a mean gray of 94
# (auto: 113) at 30 fps. Tune both with python -m tools.realsense_viewer --exposure 50
# --gain 128; rod_servo's perf line shows the image's mean gray (too dark below ~40).
# Default since 2026-11-10 (later): "auto" -- 0.5 ms fixed was too dark in places (mean gray
# 37-40). ARM_COLOR_EXPOSURE=5 / 50 fixes it at 0.5 / 5 ms again, with ARM_COLOR_GAIN.
COLOR_EXPOSURE = os.environ.get("ARM_COLOR_EXPOSURE", "auto")
COLOR_GAIN = os.environ.get("ARM_COLOR_GAIN", "128")


def set_color_exposure(profile, exposure=COLOR_EXPOSURE, gain=COLOR_GAIN):
    """Fixed exposure and gain on the started pipeline's color sensor, or exposure "auto":
    auto exposure and the default gain. The camera keeps these until they are set again
    (across runs), hence "auto" set explicitly. Values outside the sensor's range are
    clamped. Returns a line to print."""
    sensor = profile.get_device().first_color_sensor()
    if str(exposure).strip().lower() == "auto":
        # gain first: on the D435 setting the gain turns auto exposure off
        sensor.set_option(rs.option.gain, sensor.get_option_range(rs.option.gain).default)
        sensor.set_option(rs.option.enable_auto_exposure, 1)
        return "color exposure: auto"
    sensor.set_option(rs.option.enable_auto_exposure, 0)
    if sensor.supports(rs.option.auto_exposure_priority):
        sensor.set_option(rs.option.auto_exposure_priority, 0)   # never drop the frame rate for light
    for option, value in ((rs.option.exposure, exposure), (rs.option.gain, gain)):
        r = sensor.get_option_range(option)
        sensor.set_option(option, float(min(max(float(value), r.min), r.max)))
    return (f"color exposure fixed: {sensor.get_option(rs.option.exposure):g} "
            f"(x0.1 ms on the D435), gain {sensor.get_option(rs.option.gain):g} "
            f"(ARM_COLOR_EXPOSURE / ARM_COLOR_GAIN; auto: ARM_COLOR_EXPOSURE=auto)")


def start_camera(exposure="auto", gain=COLOR_GAIN):
    """Start color + depth streams, with depth to be aligned to color. The color exposure:
    the camera's auto exposure (default), or fixed with `gain` (set_color_exposure; the
    visual servo passes COLOR_EXPOSURE, COLOR_GAIN).

    Returns (pipeline, align, intrinsics, depth_scale). `intrinsics` are the
    color stream's, which match depth frames after `align.process`.
    """
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(CAMERA_SERIAL)
    config.enable_stream(rs.stream.color, *COLOR_MODE[:2], rs.format.bgr8, COLOR_MODE[2])
    config.enable_stream(rs.stream.depth, *DEPTH_MODE[:2], rs.format.z16, DEPTH_MODE[2])
    profile = pipeline.start(config)
    line = set_color_exposure(profile, exposure, gain)
    if str(exposure).strip().lower() != "auto":
        print(line)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color)
    return pipeline, align, intr, depth_scale


class RealSenseCamera:
    """The D435 as real.rod_servo reads it: color + raw depth (not aligned -- the wall needs
    only a sparse cloud, deprojected with the depth stream's own intrinsics and moved into
    the color frame with the factory extrinsics; alignment costs ~12 ms a frame on the
    Jetson). Same face as sim/gz_camera.GzCamera: wait() -> (color BGR, depth m, time),
    intr (color), depth_intr, depth_R / depth_t (p_color = p_depth @ depth_R + depth_t)."""

    def __init__(self, exposure=COLOR_EXPOSURE, gain=COLOR_GAIN):
        import numpy as np

        self._np = np
        self.pipeline, _, self.intr, self.depth_scale = start_camera(exposure, gain)
        active = self.pipeline.get_active_profile()
        depth_profile = active.get_stream(rs.stream.depth).as_video_stream_profile()
        self.depth_intr = depth_profile.get_intrinsics()
        ex = depth_profile.get_extrinsics_to(active.get_stream(rs.stream.color))
        self.depth_R, self.depth_t = np.array(ex.rotation).reshape(3, 3), np.array(ex.translation)

    def wait(self, timeout_s=5.0):
        np = self._np
        while True:
            frames = self.pipeline.wait_for_frames(int(timeout_s * 1000))
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if color_frame and depth_frame:
                break
        color = np.asanyarray(color_frame.get_data()).copy()
        depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.depth_scale
        return color, depth, time.time()

    def stop(self):
        self.pipeline.stop()
