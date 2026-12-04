"""Arm-free stand-in for legacy.visual_servo's remote mode, for testing the
ground link (video down, commands up) before the Jetson and arm are on it.

Runs the same detection -> CircleTracker -> ManualSelector -> remote_link
path as visual_servo, and shows the annotated frame like it, but moves
nothing. The source is either synthetic red circles drifting around the frame
(no camera needed; they still go through RedCircleDetector) or a RealSense.
A millisecond clock is drawn in the corner: photograph this screen and the
ground station's together to read the end-to-end video latency.

    # stand-in computer (its HDMI output goes to the video link, e.g. Herelink)
    python -m legacy.remote_demo --remote udp:5005 --fullscreen
    python -m legacy.remote_demo --remote udp:5005 --source realsense --fullscreen

    # ground station
    python -m real.ground_station --video rtsp://192.168.42.129:8554/fpv_stream --link udp:<stand-in-ip>:5005

Keys (in the demo window): digits + Enter select by ID, 0 + Enter releases,
f toggles fullscreen, Esc / q quits.
"""

import argparse
import math
import time

import cv2
import numpy as np

from legacy.red_circle_detector import CircleTracker, RedCircleDetector
from real.remote_link import open_command_link
from legacy.servo_target import ManualSelector, visible_ids
from real.video_stream import MjpegServer

WIN = "Remote demo"


class SyntheticScene:
    """A few red discs drifting on slow Lissajous paths over a gray, textured background.

    Each disc stays in its own column of the frame, so they never touch: two
    touching discs would detect as one blob.
    """

    def __init__(self, width=1280, height=720, n=3, radius=45):
        self.w, self.h, self.r = width, height, radius
        rng = np.random.default_rng(0)
        self.bg = np.clip(rng.normal(110, 12, (height, width, 3)), 0, 255).astype(np.uint8)
        for x in range(0, width, 80):
            cv2.line(self.bg, (x, 0), (x, height), (90, 90, 90), 1)
        for y in range(0, height, 80):
            cv2.line(self.bg, (0, y), (width, y), (90, 90, 90), 1)
        self.paths = [(rng.uniform(0.05, 0.15), rng.uniform(0.05, 0.15), rng.uniform(0, 2 * math.pi))
                      for _ in range(n)]

    def frame(self, t):
        img = self.bg.copy()
        col_w = self.w / len(self.paths)
        m = self.r + 20  # margin: keeps discs off the column and frame edges
        for i, (fx, fy, phase) in enumerate(self.paths):
            u = i * col_w + m + (col_w - 2 * m) * (0.5 + 0.5 * math.sin(2 * math.pi * fx * t + phase))
            v = m + (self.h - 2 * m) * (0.5 + 0.5 * math.sin(2 * math.pi * fy * t + 2 * phase))
            cv2.circle(img, (int(u), int(v)), self.r, (30, 30, 220), -1, cv2.LINE_AA)
        return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--remote", metavar="SPEC", required=True,
                   help="command link, as for visual_servo, e.g. udp:5005")
    p.add_argument("--link-timeout-s", type=float, default=3.0)
    p.add_argument("--source", choices=("synthetic", "realsense"), default="synthetic")
    p.add_argument("--fullscreen", action="store_true",
                   help="borderless fullscreen window, for an HDMI video link")
    p.add_argument("--stream-port", type=int, default=None,
                   help="also serve the annotated video as MJPEG (for a video link over IP)")
    args = p.parse_args()

    link = open_command_link(args.remote, args.link_timeout_s)
    streamer = MjpegServer(args.stream_port) if args.stream_port else None
    print(f"remote: waiting for the ground station on {args.remote}")

    pipeline = None
    if args.source == "realsense":
        from so101.camera_config import DETECTOR_KWARGS, start_camera
        pipeline, align, intr, depth_scale = start_camera()
        detector = RedCircleDetector(**DETECTOR_KWARGS)
    else:
        scene = SyntheticScene()
        detector = RedCircleDetector()
    circles = CircleTracker(gate_px=detector.consistency_px, confirm_frames=detector.consistency_frames)
    selector = ManualSelector(remote=True)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    fullscreen = args.fullscreen
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

    key, link_was_ok, t_status = 0xFF, False, 0.0
    started = False  # the ground station's start allows selecting targets; stop or link loss revokes it
    last_cmd = None  # (text, time) of the latest command received, drawn for latency checks
    fps, t_prev, t0 = 0.0, time.time(), time.time()
    try:
        while True:
            if pipeline is not None:
                frames = align.process(pipeline.wait_for_frames(5000))
                color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                color = np.asanyarray(color_frame.get_data())
                depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
                dets, _ = detector.detect_all(color, depth_m, intr)
            else:
                color = scene.frame(time.time() - t0)
                dets, _ = detector.detect_all(color)
                time.sleep(max(0.0, 1 / 30 - (time.time() - t_prev)))  # ~30 fps like the camera
            now = time.time()
            tracks = circles.update(dets, now)

            # Same start / stop rules as visual_servo, minus the arm.
            cmds, results, to_selector = link.poll(), {}, []
            for cmd in cmds:
                if cmd.op == "start":
                    started = True
                elif cmd.op in ("stop", "home"):
                    started = False
                    selector.release()
                    print("remote: stop (demo: no arm to send home)")
                elif cmd.op == "reset_wall":
                    print("remote: reset_wall (demo: no wall)")
                elif cmd.op == "mode":
                    results[cmd.seq] = "no arm (demo)"
                elif cmd.op in ("select_at", "select_id") and not started:
                    results[cmd.seq] = "not started"
                else:
                    to_selector.append(cmd)
            selector.update(tracks, key if started else 0xFF, now, commands=to_selector,
                            frame_size=(color.shape[1], color.shape[0]))
            link_ok = link.link_ok(now)
            if link_was_ok and not link_ok:
                print(f"LINK LOST: no word from the ground station for {args.link_timeout_s:.0f} s "
                      "-- stopping")
                started = False
                selector.release()
            elif link_ok and not link_was_ok:
                print("remote: ground station connected")
            link_was_ok = link_ok
            for cmd in cmds:
                result = results.get(cmd.seq, selector.results.get(cmd.seq, "ok"))
                link.ack(cmd.seq, result)
                last_cmd = (f"{cmd.op}" + (f" ({cmd.u:.2f}, {cmd.v:.2f})" if cmd.op == "select_at" else "")
                            + (f" #{cmd.id}" if cmd.op == "select_id" else "") + f" -> {result}", now)
            if cmds or now - t_status >= 0.5:
                t_status = now
                link.send_status(dict(
                    selected=selector.track.id if selector.track is not None else None,
                    target_visible=selector.track is not None and selector.track.visible,
                    visible=visible_ids(tracks), plan="demo", wall=False, started=started, rc="off"))

            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            selector.draw(color, tracks, fps)
            h, w = color.shape[:2]
            cv2.putText(color, "link: ok" if link_ok else "link: LOST" if link.last_heard is not None
                        else "link: waiting for the ground station", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if link_ok else (0, 0, 255), 2, cv2.LINE_AA)
            if last_cmd is not None:
                cv2.putText(color, f"last command: {last_cmd[0]}  ({now - last_cmd[1]:.1f} s ago)", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(color, "ARM: STARTED (demo, no arm)" if started
                        else "ARM: STOPPED -- press s on the ground station to start", (10, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if started else (0, 165, 255), 2, cv2.LINE_AA)
            clock = time.strftime("%H:%M:%S", time.localtime(now)) + f".{int(now * 1000) % 1000:03d}"
            cv2.putText(color, clock, (w - 330, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.putText(color, clock, (w - 330, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)

            if streamer is not None:
                streamer.publish(color)
            cv2.imshow(WIN, color)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    except KeyboardInterrupt:
        pass
    finally:
        if pipeline is not None:
            pipeline.stop()
        cv2.destroyAllWindows()
        link.close()
        if streamer is not None:
            streamer.close()


if __name__ == "__main__":
    main()
