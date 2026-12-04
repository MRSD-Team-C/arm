"""
Red circle detector for an Intel RealSense depth camera (tested with D435).

For every frame it finds all red circles in the color image and reports each
one's pixel center (u, v), radius in pixels, depth in meters, and the 3D
position of the center in the camera frame (X right, Y down, Z forward).
CircleTracker gives every circle a persistent ID, drawn next to it; type an ID
and press Enter to select that circle and print its position.

XYZ is calculated using 3d reconstruction from u, v, depth, using the intrinsics and pinhole camera model.

Depth is taken from the depth frame aligned to color, as the median over the
red pixels inside the detected circle, so a hollow ring or a few missing depth
pixels do not corrupt the reading.

Controls (in the video window):
  digits      type a target ID (Backspace deletes)
  Enter       select the typed ID; 0 + Enter releases the selection
  m           toggle the HSV mask window (useful for tuning thresholds)
  q / Esc     quit

Usage:
  python -m legacy.red_circle_detector
  python -m legacy.red_circle_detector --width 1280 --height 720 --fps 15
  python -m legacy.red_circle_detector --min-sat 80 --min-val 50 --min-radius 10
  python -m legacy.red_circle_detector --no-gui --select 1
"""

import argparse
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs

from so101.camera_config import CAMERA_SERIAL


@dataclass
class Detection:
    u: float                 # center column in pixels
    v: float                 # center row in pixels
    radius: float            # pixels
    depth_m: float | None    # distance along the optical axis, None if no valid depth
    xyz_m: tuple | None      # 3D center in the camera frame, None if no valid depth
    confirmed: bool          # passed the temporal consistency gate


class RedCircleDetector:
    def __init__(self, min_sat=100, min_val=60, min_area=300.0, min_radius=20.0,
                 min_circularity=0.6, consistency_px=60.0, consistency_frames=3):
        self.min_sat = min_sat
        self.min_val = min_val
        self.min_area = min_area
        self.min_radius = min_radius
        self.min_circularity = min_circularity
        self.consistency_px = consistency_px
        self.consistency_frames = consistency_frames
        self._prev_center = None
        self._count = 0
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Red wraps around hue 0 in OpenCV's 0-180 hue range.
        m1 = cv2.inRange(hsv, (0, self.min_sat, self.min_val), (10, 255, 255))
        m2 = cv2.inRange(hsv, (160, self.min_sat, self.min_val), (180, 255, 255))
        m = cv2.bitwise_or(m1, m2)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._kernel)
        return m

    def find_circles(self, mask):
        """Return (u, v, radius) of every sufficiently circular red blob, largest first."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            (x, y), r = cv2.minEnclosingCircle(cnt)
            if r < self.min_radius:
                continue
            if area / (math.pi * r * r) < self.min_circularity:
                continue
            found.append((area, (x, y, r)))
        found.sort(key=lambda a: -a[0])
        return [c for _, c in found]

    def find_circle(self, mask):
        """Return (u, v, radius) of the largest sufficiently circular red blob, or None."""
        circles = self.find_circles(mask)
        return circles[0] if circles else None

    def _update_consistency(self, center):
        if center is None:
            self._prev_center, self._count = None, 0
            return False
        if self._prev_center is not None and math.dist(center, self._prev_center) <= self.consistency_px:
            self._count += 1
        else:
            self._count = 1
        self._prev_center = center
        return self._count >= self.consistency_frames

    @staticmethod
    def circle_depth(depth_m, mask, u, v, r):
        """Median depth (m) of red pixels inside the circle; falls back to the inner disk."""
        h, w = depth_m.shape
        x0, x1 = max(int(u - r), 0), min(int(u + r) + 1, w)
        y0, y1 = max(int(v - r), 0), min(int(v + r) + 1, h)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist2 = (xx - u) ** 2 + (yy - v) ** 2
        d = depth_m[y0:y1, x0:x1]

        red = (dist2 <= r * r) & (mask[y0:y1, x0:x1] > 0) & (d > 0)
        if red.sum() >= 10:
            return float(np.median(d[red]))
        inner = (dist2 <= (0.5 * r) ** 2) & (d > 0)
        if inner.sum() >= 10:
            return float(np.median(d[inner]))
        return None

    def detect(self, bgr, depth_m=None, intrinsics=None):
        """Run detection on one frame. Returns (Detection or None, mask)."""
        mask = self.mask(bgr)
        circle = self.find_circle(mask)
        confirmed = self._update_consistency(circle[:2] if circle else None)
        if circle is None:
            return None, mask

        return self._measure(circle, mask, depth_m, intrinsics, confirmed), mask

    def detect_all(self, bgr, depth_m=None, intrinsics=None):
        """Detect every red circle in one frame. Returns (list of Detection, largest first; mask).

        No temporal gate here: `confirmed` is False until a CircleTracker confirms the track.
        """
        mask = self.mask(bgr)
        dets = [self._measure(c, mask, depth_m, intrinsics, False) for c in self.find_circles(mask)]
        return dets, mask

    def _measure(self, circle, mask, depth_m, intrinsics, confirmed):
        u, v, r = circle
        depth, xyz = None, None
        if depth_m is not None:
            depth = self.circle_depth(depth_m, mask, u, v, r)
            if depth is not None and intrinsics is not None:
                xyz = tuple(rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], depth))
        return Detection(u, v, r, depth, xyz, confirmed)


@dataclass
class Track:
    id: int | None           # None while tentative (not yet confirmed)
    det: Detection           # latest detection (the last seen one while the track is missing)
    hits: int                # consecutive frames matched
    visible: bool            # matched in the latest frame
    last_seen: float         # time of the latest match


class CircleTracker:
    """Gives each red circle a persistent integer ID across frames.

    Detections are matched to tracks greedily, closest pairs first, within
    max(gate_px, track radius); a track that is currently missing gets twice
    that gate so a circle reappearing near its last position keeps its ID.
    A track receives an ID only after confirm_frames consecutive matches, so
    one-frame noise never gets one; tentative tracks die on their first miss,
    confirmed ones after max_age_s unseen. IDs are the smallest free positive
    integers, which keeps them short to type.
    """

    def __init__(self, gate_px=60.0, confirm_frames=3, max_age_s=10.0):
        self.gate_px = gate_px
        self.confirm_frames = confirm_frames
        self.max_age_s = max_age_s
        self._tracks = []

    def reset(self):
        self._tracks = []

    def update(self, detections, now=None):
        """Feed one frame's detections. Returns {id: Track} of confirmed tracks (visible or missing)."""
        now = time.time() if now is None else now
        pairs = []
        for ti, trk in enumerate(self._tracks):
            gate = max(self.gate_px, trk.det.radius) * (1.0 if trk.visible else 2.0)
            for di, det in enumerate(detections):
                dist = math.hypot(det.u - trk.det.u, det.v - trk.det.v)
                if dist <= gate:
                    # Confirmed tracks claim detections before tentative ones.
                    pairs.append((trk.id is None, dist, ti, di))
        pairs.sort()

        used_t, used_d = set(), set()
        for _, _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            trk = self._tracks[ti]
            trk.det, trk.hits, trk.visible, trk.last_seen = detections[di], trk.hits + 1, True, now

        kept = []
        for ti, trk in enumerate(self._tracks):
            if ti not in used_t:
                trk.visible, trk.hits = False, 0
                if trk.id is None or now - trk.last_seen > self.max_age_s:
                    continue
            kept.append(trk)
        for di, det in enumerate(detections):
            if di not in used_d:
                kept.append(Track(None, det, 1, True, now))
        self._tracks = kept

        in_use = {trk.id for trk in kept if trk.id is not None}
        for trk in kept:
            if trk.id is None and trk.hits >= self.confirm_frames:
                trk.id = next(i for i in range(1, len(in_use) + 2) if i not in in_use)
                in_use.add(trk.id)
            if trk.visible:
                trk.det.confirmed = trk.id is not None
        return {trk.id: trk for trk in kept if trk.id is not None}


def draw(frame, det, fps):
    if det is None:
        text, color = "circle: none", (0, 0, 255)
    else:
        color = (0, 255, 0) if det.confirmed else (0, 200, 255)
        c = (int(round(det.u)), int(round(det.v)))
        cv2.circle(frame, c, int(round(det.radius)), color, 2)
        cv2.drawMarker(frame, c, (255, 255, 255), cv2.MARKER_CROSS, 12, 2)
        depth_txt = f"{det.depth_m:.3f} m" if det.depth_m is not None else "no depth"
        text = f"u={det.u:.0f} v={det.v:.0f} r={det.radius:.0f}px  d={depth_txt}"
        if det.xyz_m is not None:
            X, Y, Z = det.xyz_m
            cv2.putText(frame, f"XYZ=({X:+.3f}, {Y:+.3f}, {Z:+.3f}) m", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} fps", (frame.shape[1] - 95, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    h, w = frame.shape[:2]
    cv2.drawMarker(frame, (w // 2, h // 2), (255, 0, 0), cv2.MARKER_CROSS, 20, 1)


class IdInput:
    """Collects a typed target ID from cv2.waitKey codes: digits, Backspace, Enter."""

    def __init__(self, max_digits=3):
        self.buffer = ""
        self.max_digits = max_digits

    def feed(self, key):
        """Returns the entered ID on Enter (0 means release the selection), otherwise None."""
        if ord("0") <= key <= ord("9"):
            if len(self.buffer) < self.max_digits:
                self.buffer += chr(key)
        elif key in (8, 127):  # Backspace / Delete
            self.buffer = self.buffer[:-1]
        elif key in (10, 13, 141) and self.buffer:  # Enter, keypad Enter
            value, self.buffer = int(self.buffer), ""
            return value
        return None


def _text(frame, s, org, color, scale=0.6):
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def _dashed_circle(frame, c, r, color, thickness, dash_deg=15):
    for a in range(0, 360, 2 * dash_deg):
        cv2.ellipse(frame, c, (r, r), 0, a, a + dash_deg, color, thickness, cv2.LINE_AA)


def draw_tracks(frame, tracks, selected_id, typed, fps, header=True):
    """Draw every visible tracked circle with its #ID (selected one thick green) and a selection header.

    `tracks` is CircleTracker.update()'s {id: Track}; a selected track that is
    currently missing is drawn dashed gray at its last position. header=False
    leaves out the selection header and the type-an-ID prompt (when a ground
    station shows the selection instead).
    """
    green, orange, gray, red = (0, 255, 0), (0, 165, 255), (160, 160, 160), (0, 0, 255)
    for tid, trk in sorted(tracks.items()):
        d, sel = trk.det, tid == selected_id
        c, r = (int(round(d.u)), int(round(d.v))), int(round(d.radius))
        if trk.visible:
            color = green if sel else orange
            cv2.circle(frame, c, r, color, 4 if sel else 2)
            cv2.drawMarker(frame, c, (255, 255, 255), cv2.MARKER_CROSS, 12, 2)
        elif sel:
            color = gray
            _dashed_circle(frame, c, r, color, 2)
        else:
            continue
        label = f"#{tid}" + (f"  {d.depth_m:.2f}m" if d.depth_m is not None else "")
        _text(frame, label, (max(c[0] - r, 5), max(c[1] - r - 10, 20)), color, scale=0.8)

    h, w = frame.shape[:2]
    _text(frame, f"{fps:4.1f} fps", (w - 95, 28), (255, 255, 255))
    cv2.drawMarker(frame, (w // 2, h // 2), (255, 0, 0), cv2.MARKER_CROSS, 20, 1)
    if not header:
        return
    visible = sorted(tid for tid, trk in tracks.items() if trk.visible)
    sel = tracks.get(selected_id) if selected_id is not None else None
    line2 = None
    if selected_id is None:
        head, color = f"no target selected  (visible IDs: {visible or 'none'})", orange
    elif sel is None:
        head, color = f"target #{selected_id}: lost", red
    elif not sel.visible:
        head, color = f"target #{selected_id}: missing for {time.time() - sel.last_seen:.1f} s", gray
    else:
        d, color = sel.det, green
        depth_txt = f"{d.depth_m:.3f} m" if d.depth_m is not None else "no depth"
        head = f"target #{selected_id}: u={d.u:.0f} v={d.v:.0f} r={d.radius:.0f}px  d={depth_txt}"
        if d.xyz_m is not None:
            line2 = "XYZ=(%+.3f, %+.3f, %+.3f) m" % d.xyz_m
    _text(frame, head, (10, 28), color)
    if line2:
        _text(frame, line2, (10, 55), color)

    prompt = f"select id: {typed}_" if typed else "type ID + Enter to select, 0 + Enter to release"
    _text(frame, prompt, (10, h - 15), (255, 255, 255))


# Full-FOV (16:9) modes, cheapest last, for when USB 2 bandwidth rejects the requested one.
FALLBACK_MODES = [(848, 480, 30), (848, 480, 15), (640, 360, 30), (1280, 720, 6), (424, 240, 30)]


def start_pipeline(width, height, fps):
    modes = [(width, height, fps)] + [m for m in FALLBACK_MODES if m != (width, height, fps)]
    for w, h, f in modes:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(CAMERA_SERIAL)
        config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, f)
        config.enable_stream(rs.stream.depth, w, h, rs.format.z16, f)
        try:
            return pipeline, pipeline.start(config)
        except RuntimeError as e:
            print(f"Mode {w}x{h} @ {f} fps not available: {e}")
    raise SystemExit("Could not start the camera in any mode. Is it plugged in?")


def main():
    p = argparse.ArgumentParser(description="Detect a red circle and report its center, radius and depth")
    # The D435 color sensor is 16:9; 4:3 modes such as 640x480 crop the sides of the FOV.
    p.add_argument("--width", type=int, default=848)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--min-sat", type=int, default=100, help="HSV saturation lower bound")
    p.add_argument("--min-val", type=int, default=60, help="HSV value lower bound")
    p.add_argument("--min-area", type=float, default=300.0, help="min contour area in px^2")
    p.add_argument("--min-radius", type=float, default=20.0, help="min enclosing radius in px")
    p.add_argument("--min-circularity", type=float, default=0.6, help="contour area / enclosing circle area")
    p.add_argument("--consistency-px", type=float, default=60.0)
    p.add_argument("--consistency-frames", type=int, default=3)
    p.add_argument("--max-age-s", type=float, default=10.0,
                   help="keep a circle's ID this long after it disappears, so it keeps it if it comes back")
    p.add_argument("--select", type=int, default=None, help="ID to select at startup (e.g. with --no-gui)")
    p.add_argument("--print-hz", type=float, default=5.0, help="terminal print rate, 0 to disable")
    p.add_argument("--no-gui", action="store_true")
    args = p.parse_args()

    pipeline, profile = start_pipeline(args.width, args.height, args.fps)

    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = color_profile.get_intrinsics()
    align = rs.align(rs.stream.color)
    hfov = math.degrees(2 * math.atan(intr.width / (2 * intr.fx)))
    vfov = math.degrees(2 * math.atan(intr.height / (2 * intr.fy)))
    print(f"Streaming {intr.width}x{intr.height} @ {color_profile.fps()} fps  FOV {hfov:.1f} x {vfov:.1f} deg  "
          f"fx={intr.fx:.1f} fy={intr.fy:.1f} cx={intr.ppx:.1f} cy={intr.ppy:.1f}")

    if not args.no_gui:
        cv2.namedWindow("Red circle detector", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow("Red circle detector", intr.width, intr.height)

    detector = RedCircleDetector(args.min_sat, args.min_val, args.min_area, args.min_radius,
                                 args.min_circularity, args.consistency_px, args.consistency_frames)
    tracker = CircleTracker(gate_px=args.consistency_px, confirm_frames=args.consistency_frames,
                            max_age_s=args.max_age_s)
    id_input = IdInput()
    selected_id = args.select
    selection_seen = False

    show_mask = False
    fps, t_prev, t_print = 0.0, time.time(), 0.0
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames(5000))
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale

            dets, mask = detector.detect_all(color, depth_m, intr)
            now = time.time()
            tracks = tracker.update(dets, now)
            if selected_id in tracks:
                selection_seen = True
            elif selected_id is not None and selection_seen:
                # --select may name an ID before it exists; only clear one that existed and expired.
                print(f"target #{selected_id} lost for {args.max_age_s:.0f} s -- selection cleared")
                selected_id = None

            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            if args.print_hz > 0 and now - t_print >= 1.0 / args.print_hz:
                t_print = now
                trk = tracks.get(selected_id)
                if trk is not None and trk.visible:
                    d = trk.det
                    depth = f"{d.depth_m:.3f} m" if d.depth_m is not None else "n/a"
                    xyz = ("(%+.3f, %+.3f, %+.3f) m" % d.xyz_m) if d.xyz_m else "n/a"
                    print(f"#{selected_id}  center=({d.u:.1f}, {d.v:.1f}) px  radius={d.radius:.1f} px  "
                          f"depth={depth}  xyz={xyz}")
                else:
                    visible = sorted(tid for tid, t in tracks.items() if t.visible)
                    state = "no target selected" if selected_id is None else f"#{selected_id} not visible"
                    print(f"{state}  visible IDs: {visible or 'none'}")

            if args.no_gui:
                continue
            draw_tracks(color, tracks, selected_id, id_input.buffer, fps)
            cv2.imshow("Red circle detector", color)
            if show_mask:
                cv2.imshow("Mask", mask)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                show_mask = not show_mask
                if not show_mask:
                    cv2.destroyWindow("Mask")
            entered = id_input.feed(key)
            if entered == 0:
                print("selection released")
                selected_id, selection_seen = None, False
            elif entered is not None:
                if entered in tracks:
                    print(f"selected target #{entered}")
                    selected_id, selection_seen = entered, True
                else:
                    print(f"no circle with ID {entered} -- visible IDs: "
                          f"{sorted(tid for tid, t in tracks.items() if t.visible) or 'none'}")
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
