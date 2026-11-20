"""Ground station for real.visual_servo's remote mode: watch the robot's
annotated camera video and pick the circle the arm should follow by clicking it.

Runs on the operator's computer; needs only OpenCV + numpy (no RealSense, and
no lerobot unless a leader arm is used). Start visual_servo on the robot
computer with --remote, then:

    # the drone over Herelink: H.264 from rod_servo --h264-port 5600, the Jetson at
    # 192.168.144.20, and the leader arm if it is plugged in -- all defaults
    python -m real.ground_station
    # H.264 over IP, spelled out
    python -m real.ground_station --video udp://0.0.0.0:5600 --link udp:192.168.144.20:5005
    # MJPEG over IP (--stream-port 8080)
    python -m real.ground_station --video http://<robot-ip>:8080/stream.mjpg --link udp:<robot-ip>:5005
    # video over Herelink's own channel (robot HDMI/DP -> air unit -> ground unit RTSP)
    python -m real.ground_station --video rtsp://192.168.42.129:8554/fpv_stream --link udp:192.168.144.20:5005
    # with the SO-101 leader arm plugged in, for teleop
    python -m real.ground_station --video udp://0.0.0.0:5600 --link udp:192.168.144.20:5005 --leader-port /dev/ttyACM0

Controls: buttons under the video (grayed out while they would be refused).
  START        the arm may follow a target from now on
  STOP         release the target and return home now (pick again only after
               the next START)
  TELEOP       (needs --leader-port, and START first) the arm follows the leader
               arm -- slowly until it has caught up with it, then at full speed.
               Hold the leader near the arm's pose shown in the video before
               clicking, and keep it still while the arm aligns.
  AUTO         (in teleop) back to targets: the arm holds, then returns home
               unless a circle is picked (STOP sends it home now)
  RELEASE      drop the target and return home now, still started: sent as STOP
               then START (a plain release makes the robot hold for its
               --home-after-s first)
  HOVER        (rod_servo with real.wall_hover running) the drone holds itself at the
               wall: the tag nearest the image centre now is the reference, PX4 goes
               to Offboard. HOVER OFF hands it back in Position mode. Independent of
               START / STOP: the arm goes on with its own target meanwhile
  QUIT         quit the ground station only (also q / Esc) -- the robot stops
               (target released, arm home) once it stops hearing heartbeats
               (--link-timeout-s)
  click on the video   follow the board point under the cursor -- or the circle
               within 40 px of it (rod_servo); the nearest circle (visual_servo,
               tag_servo). The robot draws the target: that is the confirmation.
               Not while the video is stale: the robot would pick from what it
               sees now, not from the frozen picture

Wall map (under the video, right of the buttons; not on the video): the whole target
wall from --board (calibration/wall_board.json: the four sheets, their tags and
circles C1-C4, in blue), with the robot's target on it -- magenta, green once the rod touches it.

The status lines under the buttons show the link (age of the last status from
the robot), whether the arm is started, its path (with the followed target's
number) and wall, and the last command's outcome ("not started": START first; "rc stop": the RC switch
says stop; "no leader arm data": the robot hears no leader frames). With
--leader-port, the leader arm's angles are streamed to the robot all the time
(~30 Hz; the robot uses them only in teleop), and the third line shows them. The
last two (orange): rod_servo's last "disagree:" line, for 3 s -- why the wall from
the tags and the wall from the depth didn't match in a frame (that frame is not used;
15 in a row and the wall is dropped and re-acquired).
"""

import argparse
import json
import os
import threading
import time

import cv2
import numpy as np

from real.remote_link import open_ground_link

WIN = "Ground station"
# Defaults for the drone: the Jetson over Herelink, its H.264 video (rod_servo
# --h264-port 5600), and the operator's SO-101 leader arm by its USB serial number
# (the follower's is 5B7A000362), so it can't swap with another USB serial device.
VIDEO = "udp://0.0.0.0:5600"
LINK = "udp:192.168.144.20:5005"
LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7A001385-if00"
UI_W = 1280          # bar layout width in px; scaled to the video's width
BTN_H, BTN_PAD = 44, 10   # button row: button height, padding around and between buttons
LINE_H = 26          # status text line height
BAR_H = BTN_H + 2 * BTN_PAD + 6 * LINE_H + 6   # buttons + 4 status lines + 2 for the disagree line
LINK_STALE_S = 2.0   # status older than this: show the link as lost
VIDEO_STALE_S = 1.0  # newest video frame older than this: show it as stale
# What the camera sees ahead this close to the arm's base (m; rod_servo's ahead_m, from the
# depth alone, Calibration.depth_ahead_m; 0 = no depth there: closer than the camera's
# minimum range, or the lens covered): the "TOO CLOSE" banner -- a warning only, the
# robot does nothing about it. Measured with tools/measure_wall_distance.py. None: no warning.
NEAR_WALL_M = 0.301
# The wall map in the video's top-left corner: the wall's layout (tools.make_tag_board --wall;
# the same file as the robot's calibration/wall_board.json) and the map's width (px at UI_W).
BOARD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration", "wall_board.json")
MAP_W = 300


class WallMap:
    """The whole target wall, drawn small: its sheets, tags and circles from the layout file,
    and the robot's target on it (status target_xy_mm, wall frame: +X right, +Y up)."""

    def __init__(self, board):
        self.board = board
        ext = []
        for s in board["sheets"].values():
            (cx, cy), (w, h) = s["center_m"][:2], np.array(s["page_mm"]) / 1e3
            ext += [(cx - w / 2, cy - h / 2), (cx + w / 2, cy + h / 2)]
        (self.x0, self.y0), (self.x1, self.y1) = np.min(ext, axis=0), np.max(ext, axis=0)
        self._base, self._w = None, None

    def _px(self, x, y):
        """Wall point (m) -> map pixel (float)."""
        return (x - self.x0) * self._s, (self.y1 - y) * self._s

    def _ipx(self, x, y):
        u, v = self._px(x, y)
        return round(u), round(v)

    def _render(self, w):
        """The static map, w px wide."""
        b = self.board
        self._w, self._s = w, w / (self.x1 - self.x0)
        img = np.full((round((self.y1 - self.y0) * self._s), w, 3), 235, np.uint8)
        k = w / MAP_W
        for s in b["sheets"].values():
            (cx, cy), (sw, sh) = s["center_m"][:2], np.array(s["page_mm"]) / 1e3
            cv2.rectangle(img, self._ipx(cx - sw / 2, cy + sh / 2), self._ipx(cx + sw / 2, cy - sh / 2),
                          (170, 170, 170), 1)
        half = b["tag_size_m"] / 2
        for t in b["tags"]:
            x, y = t["xyz_m"][:2]
            cv2.rectangle(img, self._ipx(x - half, y + half), self._ipx(x + half, y - half), (0, 0, 0), -1)
        r = round(b["circle_diameter_m"] / 2 * self._s)
        for c in b["circles"]:
            p = self._ipx(*c["xyz_m"][:2])
            cv2.circle(img, p, r, (220, 90, 20), max(1, round(1.5 * k)), cv2.LINE_AA)
            cv2.circle(img, p, max(1, round(1.5 * k)), (220, 90, 20), -1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(c["name"], cv2.FONT_HERSHEY_SIMPLEX, 0.4 * k, 1)
            cv2.putText(img, c["name"], (p[0] - tw // 2, p[1] + r - round(4 * k)),   # inside, under the center
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4 * k, (220, 90, 20), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (255, 255, 255), max(1, round(2 * k)))
        self._base = img

    def height(self, w):
        """The map's height in px when it is w px wide."""
        return round((self.y1 - self.y0) * w / (self.x1 - self.x0))

    def draw(self, frame, org, w, target_xy_mm=None, n=None, reached=False):
        """Paste the map onto `frame` with its top-left at org, w px wide, with the target
        (if any) on it -- magenta, green once reached; returns the map's bottom row."""
        if self._w != w:
            self._render(w)
        img = self._base.copy()
        k = w / MAP_W
        if target_xy_mm is not None:
            x, y = np.asarray(target_xy_mm, float) / 1e3
            u, v = self._px(x, y)
            inside = 0 <= u < img.shape[1] and 0 <= v < img.shape[0]
            u, v = round(np.clip(u, 0, img.shape[1] - 1)), round(np.clip(v, 0, img.shape[0] - 1))
            c = (0, 200, 0) if reached else (255, 0, 255)
            cv2.drawMarker(img, (u, v), c, cv2.MARKER_CROSS, round(18 * k), max(2, round(2 * k)), cv2.LINE_AA)
            cv2.circle(img, (u, v), round(8 * k), c, max(2, round(2 * k)), cv2.LINE_AA)
            label = (f"#{n}" if n is not None else "") + ("" if inside else " off the wall")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, 1)
            gap = round(11 * k)
            tx = u + gap if u + gap + tw < img.shape[1] - 2 else u - gap - tw   # right of it, or left at the edge
            ty = v - gap if v - gap - th > 2 else v + gap + th                  # above it, or below at the top
            cv2.rectangle(img, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 3), (255, 255, 255), -1)
            cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, c, 1, cv2.LINE_AA)
        x0, y0 = org
        h, w = img.shape[:2]
        h, w = min(h, frame.shape[0] - y0), min(w, frame.shape[1] - x0)
        if h > 0 and w > 0:
            frame[y0:y0 + h, x0:x0 + w] = img[:h, :w]
            return y0 + h
        return y0


class LatestFrameReader:
    """Reads a video URL in a background thread and keeps only the newest frame,
    so a slow UI never watches an ever-growing backlog. Reconnects every retry_s."""

    def __init__(self, url, retry_s=1.0, timeout_ms=3000):
        self.url, self.retry_s, self.timeout_ms = url, retry_s, timeout_ms
        if url.startswith("udp:"):
            # rod_servo's H.264 stream: decode each frame as it arrives (no reorder or
            # demuxer buffering); probe long enough to see a keyframe (one a second).
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                                  "fflags;nobuffer|flags;low_delay|probesize;1000000|analyzeduration;2000000"
                                  "|fifo_size;1000000|overrun_nonfatal;1")
            self.timeout_ms = max(timeout_ms, 5000)
        self._lock = threading.Lock()
        self._frame, self._t = None, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            # Bounded open/read, so a dead stream reconnects and close() can join.
            # One decoder thread: frame threading holds back a frame per thread (~0.5 s
            # of H.264 at 15 fps on a laptop's cores).
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.timeout_ms,
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.timeout_ms,
                                    cv2.CAP_PROP_N_THREADS, 1])
            while cap.isOpened() and not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                with self._lock:
                    self._frame, self._t = frame, time.time()
            cap.release()
            self._stop.wait(self.retry_s)

    def latest(self):
        """(newest frame or None, time it arrived or None)."""
        with self._lock:
            return self._frame, self._t

    def close(self):
        # Join: a thread still inside FFmpeg at interpreter exit aborts the process.
        self._stop.set()
        self._thread.join(timeout=2 * self.timeout_ms / 1000)


def _banner(img, lines, y0, color):
    """`lines` in white on a `color` band across the video from row y0; returns the band's bottom row."""
    s = img.shape[1] / UI_W
    y1 = y0 + round((14 + 30 * len(lines)) * s)
    cv2.rectangle(img, (0, y0), (img.shape[1], y1), color, -1)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (round(14 * s), y0 + round((34 + 30 * i) * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s,
                    (255, 255, 255), max(1, round(2 * s)), cv2.LINE_AA)
    return y1


def _alert_banner(img, alert):
    """The robot's alert across the top of the video, one line per " -- " part, white on red."""
    return _banner(img, ["CAN'T PLAN  " + alert.split(" -- ")[0]] + alert.split(" -- ")[1:], 0, (59, 59, 208))


def _wrap(s, width, scale, thick, lines):
    """s split at spaces into at most `lines` lines of at most width px (the last one cut with "...")."""
    out, cur = [], ""
    for word in s.split():
        t = f"{cur} {word}".strip()
        if cur and cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > width:
            out.append(cur)
            cur = word
        else:
            cur = t
    out.append(cur)
    if len(out) > lines:
        last = " ".join(out[lines - 1:])
        while last and cv2.getTextSize(last + "...", cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] > width:
            last = last[:-1]
        out = out[:lines - 1] + [last + "..."]
    return out


def _text(img, s, org, color, scale=0.55, thick=1):
    # The black outline is the same text shifted around, not a thicker stroke: OpenCV 5
    # draws thickness >= 2 in a wider bold face, so the two would drift apart.
    r = max(1, round(2.5 * scale))
    for dx in (-r, 0, r):
        for dy in (-r, 0, r):
            if dx or dy:
                cv2.putText(img, s, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick,
                            cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _hover_line(hv):
    """(text, color) of the drone hover's status line, from rod_servo's status "hover"."""
    if hv is None:
        return "drone hover: not available (rod_servo --hover-port 0, or no link)", (160, 160, 160)
    if hv.get("engage"):
        e = hv.get("err_mm") or [None] * 3
        f = lambda x: "--" if x is None else f"{x:+.0f}"   # noqa: E731
        s = (f"HOVER tag #{hv.get('tag')}: {hv.get('state', '?')} (PX4 {hv.get('px4')})" if hv.get("controller")
             else f"HOVER tag #{hv.get('tag')}: waiting for wall_hover")
        if hv.get("d") is not None and hv.get("d_ref") is not None:
            s += f"  |  d {hv['d']:.3f} -> {hv['d_ref']:.3f} m  |  err mm: depth {f(e[0])}  x {f(e[1])}  y {f(e[2])}"
        if hv.get("note"):
            s += f"  |  {hv['note']}"
        return s, (255, 255, 0)
    if hv.get("ended"):
        return f"drone hover: ended -- {hv['ended']}", (0, 165, 255)
    return ("drone hover: off" + ("" if hv.get("controller") else " (wall_hover not running)")), (160, 160, 160)


def _draw_buttons(bar, buttons, k, pressed=None):
    """Draw `buttons` (dicts: label, color, enabled, active; "right": True packs it on
    the right) in one row at the top of `bar`, sized for its width (k = width / UI_W).
    Sets each button's "rect" (x0, y0, x1, y1) in bar pixels. `pressed`: label to
    flash as just clicked."""
    pad, h = round(BTN_PAD * k), round(BTN_H * k)
    scale, thick = 0.6 * k, max(1, round(1.6 * k))
    x_left, x_right = pad, bar.shape[1] - pad
    for b in buttons:
        (tw, _), _ = cv2.getTextSize(b["label"], cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        w = max(tw + 2 * pad, round(70 * k))
        if b.get("right"):
            x_right -= w
            x0 = x_right
            x_right -= pad
        else:
            x0 = x_left
            x_left += w + pad
        b["rect"] = (x0, pad, x0 + w, pad + h)
        fill = b["color"] if b["enabled"] else (70, 70, 70)
        if b["label"] == pressed:
            fill = tuple(min(255, c + 90) for c in fill)
        cv2.rectangle(bar, b["rect"][:2], b["rect"][2:], fill, -1)
        if b["active"]:
            cv2.rectangle(bar, b["rect"][:2], b["rect"][2:], (255, 255, 255), max(2, round(3 * k)))
        _text(bar, b["label"], (x0 + (w - tw) // 2, pad + (h + round(16 * k)) // 2),
              (255, 255, 255) if b["enabled"] else (150, 150, 150), scale, thick)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default=VIDEO,
                   help="video URL: udp://0.0.0.0:5600 (rod_servo --h264-port 5600; the default) or "
                        "http://<robot-ip>:8080/stream.mjpg (--stream-port 8080)")
    p.add_argument("--link", default=LINK, help=f"command link, udp:<robot-ip>:5005 (default {LINK})")
    p.add_argument("--leader-port", default=LEADER_PORT if os.path.exists(LEADER_PORT) else None,
                   help="serial port of the SO-101 leader arm, for teleop (default: the team's leader "
                        "arm if it is plugged in; 'none': no leader arm)")
    p.add_argument("--leader-id", default=None,
                   help="the leader arm's LeRobot calibration id (in calibration/lerobot/)")
    p.add_argument("--leader-hz", type=float, default=30.0, help="leader frames sent per second")
    p.add_argument("--board", default=BOARD,
                   help="the wall's layout for the map in the top-left corner (the robot's "
                        "calibration/wall_board.json; 'none': no map)")
    args = p.parse_args()

    wall_map = None
    if args.board != "none":
        try:
            with open(args.board) as f:
                wall_map = WallMap(json.load(f))
        except (OSError, ValueError, KeyError) as e:
            print(f"no wall map ({args.board}: {e})")

    if args.leader_port == "none":
        args.leader_port = None
    if args.leader_port is None:
        print(f"no leader arm (looked for {LEADER_PORT}): TELEOP is off")
    link = open_ground_link(args.link)
    streamer = None
    if args.leader_port:
        from real.teleop import LEADER_ID, LeaderArm, LeaderStreamer
        streamer = LeaderStreamer(LeaderArm(args.leader_port, args.leader_id or LEADER_ID), link, args.leader_hz)
    reader = LatestFrameReader(args.video)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    # size: video (w, h) shown, None while there is none; click: (x, y, t) of the last click
    # on the video; last: (seq, label) of the last command; buttons: this frame's, with
    # their rects; bar_y: top of the bar in the window; pressed: (label, t) of the last
    # button clicked; quit: the QUIT button was clicked; stale: the video is stale (clicks
    # on it are not sent)
    ui = dict(size=None, click=None, last=None, buttons=[], bar_y=None, pressed=None, quit=False, stale=False)

    def send(op, label, **fields):
        seq = link.send(op, **fields)
        ui["last"] = (seq, label)
        return seq

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if ui["bar_y"] is not None and y >= ui["bar_y"]:
            for b in ui["buttons"]:
                x0, y0, x1, y1 = b["rect"]
                if x0 <= x < x1 and y0 <= y - ui["bar_y"] < y1 and b["enabled"]:
                    ui["pressed"] = (b["label"], time.time())
                    b["action"]()
            return
        if ui["size"] is None:
            return
        w, h = ui["size"]
        if 0 <= x < w and 0 <= y < h and ui["stale"]:
            ui["last"] = (None, "click ignored: the video is stale")
        elif 0 <= x < w and 0 <= y < h:
            ui["click"] = (x, y, time.time())
            send("select_at", f"click ({x}, {y})", u=x / w, v=y / h)

    cv2.setMouseCallback(WIN, on_mouse)

    def quit_():
        ui["quit"] = True

    try:
        while True:
            now = time.time()
            link.tick(now)
            status = link.poll_status()

            frame, t_frame = reader.latest()
            if frame is None:
                frame = np.full((720, 1280, 3), 40, np.uint8)
                _text(frame, f"no video from {args.video}", (40, 360), (0, 0, 255), 0.9)
                ui["size"] = None  # nothing to click on
            else:
                frame = frame.copy()
                ui["size"] = (frame.shape[1], frame.shape[0])
                ui["stale"] = now - t_frame > VIDEO_STALE_S
                if ui["stale"]:
                    _text(frame, f"VIDEO STALE ({now - t_frame:.1f} s)", (10, frame.shape[0] - 15),
                          (0, 0, 255), 0.8)
            if ui["click"] is not None and now - ui["click"][2] < 1.0:
                cv2.drawMarker(frame, ui["click"][:2], (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
            # --- the robot gave up on a target (rod_servo --max-tries): a banner over the video
            fresh = link.status_time is not None and now - link.status_time < LINK_STALE_S
            alert = status.get("alert") if status and fresh else None
            y_banner = _alert_banner(frame, alert) if alert else 0
            # --- closer than NEAR_WALL_M ahead: a warning under it, nothing else changes
            dist = status.get("ahead_m") if status and fresh else None
            if NEAR_WALL_M is not None and dist is not None and dist < NEAR_WALL_M:
                _banner(frame, [f"TOO CLOSE  {dist:.2f} m ahead of the arm (limit {NEAR_WALL_M:.2f} m)" if dist > 0
                                else "TOO CLOSE  no depth ahead: closer than the camera's range, or the lens covered",
                                "move away from the wall manually"], y_banner, (0, 110, 230))
            # --- the wall map with the robot's target on it: its own panel at the bar's right
            k = frame.shape[1] / UI_W
            panel = None
            if wall_map is not None:
                pad, mw = round(BTN_PAD * k), round(MAP_W * k)
                panel = np.zeros((wall_map.height(mw) + 2 * pad, mw + 2 * pad, 3), np.uint8)
                tgt = status if status and fresh and status.get("selected") is not None else {}
                wall_map.draw(panel, (pad, pad), mw, tgt.get("target_xy_mm"), tgt.get("selected"),
                              bool(tgt.get("reached")))

            # --- buttons, enabled from the robot's latest status (left of the map; rects in bar pixels)
            bar_h = max(round(BAR_H * k), 0 if panel is None else panel.shape[0])
            bar = np.zeros((bar_h, frame.shape[1] - (0 if panel is None else panel.shape[1]), 3), np.uint8)
            age = now - link.status_time if link.status_time is not None else None
            st = status if age is not None and age <= LINK_STALE_S else {}
            started = bool(st.get("started")) and st.get("rc") != "stop"
            teleop_on = st.get("mode") == "teleop"
            leader_ok = (streamer is not None and streamer.error is None and streamer.t is not None
                         and now - streamer.t <= 0.5)
            sel = st.get("selected")
            buttons = [
                dict(label="START", color=(0, 140, 0), enabled=True, active=started,
                     action=lambda: send("start", "start")),
                dict(label="STOP", color=(0, 0, 190), enabled=True, active=False,
                     action=lambda: send("stop", "stop + home")),
                dict(label="AUTO", color=(150, 110, 0), enabled=True, active=False,
                     action=lambda: send("mode", "auto", mode="auto")) if teleop_on else
                dict(label="TELEOP" if streamer is not None else "TELEOP (no leader)", color=(150, 110, 0),
                     enabled=started and leader_ok, active=False,
                     action=lambda: send("mode", "teleop", mode="teleop")),
                dict(label="RELEASE", color=(90, 90, 90), enabled=sel is not None, active=False,
                     action=lambda: (send("stop", "stop"), send("start", "release + home"))),
                dict(label="QUIT", color=(60, 60, 60), enabled=True, active=False, action=quit_,
                     right=True),
            ]
            hv = st.get("hover")   # the drone's wall hover (rod_servo --hover-port, real.wall_hover)
            hover_on = bool(hv and hv.get("engage"))
            buttons.insert(4, dict(label="HOVER OFF" if hover_on else "HOVER", color=(160, 110, 30),
                                   enabled=hv is not None, active=hover_on,
                                   action=(lambda: send("hover_off", "hover off")) if hover_on else
                                   (lambda: send("hover_on", "hover: hold the drone at the wall"))))
            pressed = ui["pressed"][0] if ui["pressed"] and now - ui["pressed"][1] < 0.2 else None
            _draw_buttons(bar, buttons, k, pressed)
            ui["buttons"], ui["bar_y"] = buttons, frame.shape[0]

            # --- status lines
            y0, scale, thick = round((BTN_H + 2 * BTN_PAD) * k), 0.55 * k, max(1, round(k))

            def line(i, s, color):
                _text(bar, s, (round(10 * k), y0 + round((i * LINE_H + 18) * k)), color, scale, thick)

            if age is None:
                line1, color1 = f"link: no status from {args.link} yet", (0, 0, 255)
            elif age > LINK_STALE_S:
                line1, color1 = f"link: LOST (last status {age:.1f} s ago)", (0, 0, 255)
            else:  # the followed target's number is in the path
                arm = ("RC STOP" if status.get("rc") == "stop" else
                       f"TELEOP ({status.get('teleop')}, max err {status.get('teleop_err')} deg)"
                       if status.get("mode") == "teleop" else
                       "STARTED" if status.get("started") else "STOPPED (START to start)")
                line1 = (f"link: ok  |  ARM: {arm}  |  path: {status.get('plan')}  |  "
                         f"wall: {'yes' if status.get('wall') else 'no'}"
                         + ("" if status.get("ahead_m") is None else "  |  ahead: no depth" if status["ahead_m"] <= 0
                            else f"  |  ahead: {status['ahead_m']:.2f} m"))
                color1 = ((0, 0, 255) if status.get("rc") == "stop" else
                          (255, 255, 0) if status.get("mode") == "teleop" else
                          (0, 255, 0) if status.get("started") else (0, 165, 255))
            line(0, line1, color1)
            if ui["last"] is not None:
                seq, label = ui["last"]
                result = link.results.get(seq, "sent..." if seq in link.pending() else "?")
                last = f"last: {label}" if seq is None else f"last: {label} -> {result}"
            else:
                last = "START, then click any point on the board to follow it (near a circle: the circle)"
            line(1, last, (255, 255, 255))
            if streamer is None:
                line3, color3 = "leader arm: none (--leader-port for teleop)", (160, 160, 160)
            elif streamer.error is not None or streamer.t is None or now - streamer.t > 0.5:
                line3, color3 = f"leader arm: NOT READING ({streamer.error or 'no reading yet'})", (0, 0, 255)
            else:
                line3 = (f"leader arm: {streamer.rate:.0f} Hz  "
                         + "  ".join(f"{x:+.0f}" for x in streamer.q))
                color3 = (255, 255, 0) if status and status.get("mode") == "teleop" else (255, 255, 255)
            line(2, line3, color3)
            line(3, *_hover_line(hv if st else None))
            note = st.get("disagree")
            if note:
                for i, s in enumerate(_wrap("DISAGREE  " + note, bar.shape[1] - round(20 * k), scale, thick, 2)):
                    line(4 + i, s, (0, 165, 255))
            if panel is not None:
                bar = np.hstack([bar, np.vstack([panel, np.zeros((bar_h - panel.shape[0],) + panel.shape[1:],
                                                                  np.uint8)])])
            cv2.imshow(WIN, np.vstack([frame, bar]))

            key = cv2.waitKey(15) & 0xFF
            if (ui["quit"] or key in (ord("q"), 27)
                    or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if streamer is not None:
            streamer.close()
            streamer.leader.close()
        reader.close()
        link.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
