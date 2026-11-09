"""
Live viewer for an Intel RealSense depth camera (tested with D435), with a
headless check for machines without a display (e.g. the Jetson).

Shows the color stream side by side with a colorized depth stream that is
aligned to the color frame, so pixel (u, v) means the same point in both.

Controls:
  left click  print pixel, depth (m) and 3D point in the camera frame
  s           save color PNG + raw depth .npy to ./captures/
  q / Esc     quit

--no-gui checks the arm's camera (the D435) without a window: it streams in
visual_servo's modes and prints PASS or FAIL.

Usage:
  python -m tools.realsense_viewer
  python -m tools.realsense_viewer --width 1280 --height 720 --fps 30
  python -m tools.realsense_viewer --no-depth
  python -m tools.realsense_viewer --no-gui
  python -m tools.realsense_viewer --width 1280 --height 720 --exposure 50 --gain 128
      # tune the fixed color exposure (0.1 ms units; "auto") and gain the servo uses:
      # short enough for sharp tags while the drone moves, bright enough to see them;
      # then export ARM_COLOR_EXPOSURE / ARM_COLOR_GAIN (so101/camera_config.py)
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

from so101.camera_config import (CAMERA_SERIAL, COLOR_EXPOSURE, COLOR_GAIN, COLOR_MODE, DEPTH_MODE,
                                 set_color_exposure)

# USB 2 links cannot carry the larger modes, so try progressively cheaper ones.
FALLBACK_MODES = [(640, 480, 30), (640, 480, 15), (640, 480, 6), (424, 240, 30), (424, 240, 15)]


def start_pipeline(width, height, fps, use_depth):
    modes = [(width, height, fps)] + [m for m in FALLBACK_MODES if m != (width, height, fps)]
    last_err = None
    for w, h, f in modes:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(CAMERA_SERIAL)
        config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, f)
        if use_depth:
            config.enable_stream(rs.stream.depth, w, h, rs.format.z16, f)
        try:
            profile = pipeline.start(config)
            print(f"Streaming {w}x{h} @ {f} fps" + (" (color + depth)" if use_depth else " (color only)"))
            return pipeline, profile
        except RuntimeError as e:
            last_err = e
            print(f"Mode {w}x{h} @ {f} fps not available: {e}")
    raise RuntimeError(f"Could not start any stream mode: {last_err}")


OK, FAIL = "OK  ", "FAIL"


def info(dev, field):
    return dev.get_info(field) if dev.supports(field) else "?"


def list_devices():
    devices = list(rs.context().query_devices())
    print(f"RealSense devices found: {len(devices)}")
    arm = None
    for dev in devices:
        serial = info(dev, rs.camera_info.serial_number)
        role = "arm camera (tested)" if serial == CAMERA_SERIAL else "not the arm's camera (not opened)"
        print(f"  - {info(dev, rs.camera_info.name):18s} serial={serial}  "
              f"fw={info(dev, rs.camera_info.firmware_version)}  "
              f"usb={info(dev, rs.camera_info.usb_type_descriptor)}  -> {role}")
        if serial == CAMERA_SERIAL:
            arm = dev
    return arm


def stream_test(color, depth, frames=30, timeout_ms=5000):
    """Stream `frames` framesets (visual_servo waits 5000 ms); returns (ok, message)."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(CAMERA_SERIAL)
    if color:
        config.enable_stream(rs.stream.color, color[0], color[1], rs.format.bgr8, color[2])
    if depth:
        config.enable_stream(rs.stream.depth, depth[0], depth[1], rs.format.z16, depth[2])
    try:
        pipeline.start(config)
    except RuntimeError as e:
        return False, f"could not start: {e}"
    got = 0
    try:
        t0 = time.time()
        while got < frames:
            pipeline.wait_for_frames(timeout_ms)
            got += 1
        return True, f"{got}/{frames} framesets, {got / (time.time() - t0):.1f} fps"
    except RuntimeError as e:
        return False, f"{got}/{frames} framesets: {e}"
    finally:
        pipeline.stop()


def check():
    """Headless connection and stream check; returns the exit code."""
    print(f"librealsense {rs.__version__}, arm camera serial {CAMERA_SERIAL}\n")
    if list_devices() is None:
        print(f"\n{FAIL} arm camera (serial {CAMERA_SERIAL}) not found. Check its USB cable.")
        return 1

    print("\nStream tests (visual_servo's modes):")
    tests = [
        (f"color {COLOR_MODE[0]}x{COLOR_MODE[1]}@{COLOR_MODE[2]}", COLOR_MODE, None),
        (f"depth {DEPTH_MODE[0]}x{DEPTH_MODE[1]}@{DEPTH_MODE[2]}", None, DEPTH_MODE),
        ("color + depth (visual_servo)", COLOR_MODE, DEPTH_MODE),
    ]
    passed = True
    for name, color, depth in tests:
        ok, msg = stream_test(color, depth)
        passed &= ok
        print(f"  {OK if ok else FAIL} {name}: {msg}")

    print(f"\n{'PASS' if passed else 'FAIL'}: arm camera "
          f"{'is ready for visual_servo' if passed else 'is not streaming correctly'}")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description="RealSense color/depth viewer")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-depth", action="store_true", help="stream color only")
    parser.add_argument("--max-depth", type=float, default=2.0, help="depth colormap range in meters")
    parser.add_argument("--no-gui", action="store_true",
                        help="no window: check the connection and visual_servo's stream modes instead")
    parser.add_argument("--exposure", default=COLOR_EXPOSURE,
                        help="color exposure, 0.1 ms units, or auto (default: the servo's, ARM_COLOR_EXPOSURE)")
    parser.add_argument("--gain", default=COLOR_GAIN, help="color gain with a fixed exposure (ARM_COLOR_GAIN)")
    args = parser.parse_args()
    if args.no_gui:
        return check()
    use_depth = not args.no_depth

    ctx = rs.context()
    devices = [d for d in ctx.query_devices()
               if d.get_info(rs.camera_info.serial_number) == CAMERA_SERIAL]
    if not devices:
        raise SystemExit(f"Arm camera (serial {CAMERA_SERIAL}) not found. Check the USB cable "
                         "(use a USB 3 port if possible).")
    dev = devices[0]
    print(f"Device: {dev.get_info(rs.camera_info.name)}  "
          f"serial={dev.get_info(rs.camera_info.serial_number)}  "
          f"fw={dev.get_info(rs.camera_info.firmware_version)}  "
          f"usb={dev.get_info(rs.camera_info.usb_type_descriptor)}")

    pipeline, profile = start_pipeline(args.width, args.height, args.fps, use_depth)
    print(set_color_exposure(profile, args.exposure, args.gain))

    color_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print(f"Color intrinsics: fx={color_intr.fx:.2f} fy={color_intr.fy:.2f} "
          f"cx={color_intr.ppx:.2f} cy={color_intr.ppy:.2f} "
          f"model={color_intr.model} coeffs={[round(c, 5) for c in color_intr.coeffs]}")

    align = None
    depth_scale = None
    if use_depth:
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        print(f"Depth scale: {depth_scale} m/unit")
        align = rs.align(rs.stream.color)

    state = {"depth": None}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or state["depth"] is None:
            return
        depth_img = state["depth"]
        w = depth_img.shape[1]
        u = x % w  # clicks on either panel map to the same pixel
        v = y
        z = depth_img[v, u] * depth_scale
        if z <= 0:
            print(f"pixel ({u}, {v}): no depth")
            return
        X, Y, Z = rs.rs2_deproject_pixel_to_point(color_intr, [u, v], z)
        print(f"pixel ({u}, {v}): depth={z:.3f} m  camera-frame point=({X:.3f}, {Y:.3f}, {Z:.3f}) m")

    win = "RealSense"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    os.makedirs("captures", exist_ok=True)
    t_prev = time.time()
    fps_est = 0.0

    try:
        while True:
            frames = pipeline.wait_for_frames(5000)
            if align is not None:
                frames = align.process(frames)

            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color = np.asanyarray(color_frame.get_data())

            view = color.copy()
            if use_depth:
                depth_frame = frames.get_depth_frame()
                if not depth_frame:
                    continue
                depth = np.asanyarray(depth_frame.get_data())
                state["depth"] = depth
                depth_m = depth.astype(np.float32) * depth_scale
                depth_u8 = np.clip(depth_m / args.max_depth * 255.0, 0, 255).astype(np.uint8)
                depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
                depth_color[depth == 0] = 0
                view = np.hstack((view, depth_color))

            t_now = time.time()
            fps_est = 0.9 * fps_est + 0.1 * (1.0 / max(t_now - t_prev, 1e-6))
            t_prev = t_now
            cv2.putText(view, f"{fps_est:4.1f} fps   mean gray {color[::8, ::8].mean():.0f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(f"captures/color_{stamp}.png", color)
                if use_depth:
                    np.save(f"captures/depth_{stamp}.npy", state["depth"])
                print(f"Saved captures/*_{stamp}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
