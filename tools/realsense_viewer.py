"""
Live viewer for an Intel RealSense depth camera (tested with D435).

Shows the color stream side by side with a colorized depth stream that is
aligned to the color frame, so pixel (u, v) means the same point in both.

Controls:
  left click  print pixel, depth (m) and 3D point in the camera frame
  s           save color PNG + raw depth .npy to ./captures/
  q / Esc     quit

Usage:
  python -m tools.realsense_viewer
  python -m tools.realsense_viewer --width 1280 --height 720 --fps 30
  python -m tools.realsense_viewer --no-depth
"""

import argparse
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs

# USB 2 links cannot carry the larger modes, so try progressively cheaper ones.
FALLBACK_MODES = [(640, 480, 30), (640, 480, 15), (640, 480, 6), (424, 240, 30), (424, 240, 15)]


def start_pipeline(width, height, fps, use_depth):
    modes = [(width, height, fps)] + [m for m in FALLBACK_MODES if m != (width, height, fps)]
    last_err = None
    for w, h, f in modes:
        pipeline = rs.pipeline()
        config = rs.config()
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


def main():
    parser = argparse.ArgumentParser(description="RealSense color/depth viewer")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-depth", action="store_true", help="stream color only")
    parser.add_argument("--max-depth", type=float, default=2.0, help="depth colormap range in meters")
    args = parser.parse_args()
    use_depth = not args.no_depth

    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        raise SystemExit("No RealSense device found. Check the USB cable (use a USB 3 port if possible).")
    dev = devices[0]
    print(f"Device: {dev.get_info(rs.camera_info.name)}  "
          f"serial={dev.get_info(rs.camera_info.serial_number)}  "
          f"fw={dev.get_info(rs.camera_info.firmware_version)}  "
          f"usb={dev.get_info(rs.camera_info.usb_type_descriptor)}")

    pipeline, profile = start_pipeline(args.width, args.height, args.fps, use_depth)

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
            cv2.putText(view, f"{fps_est:4.1f} fps", (10, 25),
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
    main()
