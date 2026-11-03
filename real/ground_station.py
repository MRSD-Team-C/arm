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
  #1 #2 ...    follow that circle (one button per circle the robot sees)
  RELEASE      drop the target (the arm holds, then returns home; still started)
  RESET WALL   drop the wall estimate and re-acquire it
  QUIT         quit the ground station only (also q / Esc) -- the robot stops
               (target released, arm home) once it stops hearing heartbeats
               (--link-timeout-s)
  click on the video   follow the circle under the cursor (the robot picks the
               nearest circle and draws it thick green: that is the confirmation)
  sliders      (real.tag_servo only; grayed out otherwise) the target grid's
               spacing, acceptance radius and size, sent when the mouse button
               is let go. They show the robot's values, so a refused change
               snaps back: spacing is locked while targets are queued.

The status lines under the buttons show the link (age of the last status from
the robot), whether the arm is started, the followed and visible IDs, and the
last command's outcome ("not started": START first; "rc stop": the RC switch
says stop; "no leader arm data": the robot hears no leader frames). With
--leader-port, the leader arm's angles are streamed to the robot all the time
(~30 Hz; the robot uses them only in teleop), and the third line shows them.
"""

import argparse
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
SLIDER_H = 36        # slider row height
BAR_H = BTN_H + 2 * BTN_PAD + SLIDER_H + 3 * LINE_H + 6   # buttons + sliders + 3 status lines
# real.tag_servo's grid sliders: (status / command field, label, min, max); the ranges
# match remote_link.GRID_FIELDS
GRID_SLIDERS = (("spacing_mm", "spacing", 1, 300), ("radius_mm", "radius", 0, 100), ("half", "grid", 0, 8))
LINK_STALE_S = 2.0   # status older than this: show the link as lost
VIDEO_STALE_S = 1.0  # newest video frame older than this: show it as stale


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


def _alert_banner(img, alert):
    """The robot's alert across the top of the video, one line per " -- " part, white on red."""
    s = img.shape[1] / UI_W
    lines = ["CAN'T PLAN  " + alert.split(" -- ")[0]] + alert.split(" -- ")[1:]
    cv2.rectangle(img, (0, 0), (img.shape[1], round((14 + 30 * len(lines)) * s)), (59, 59, 208), -1)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (round(14 * s), round((34 + 30 * i) * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s,
                    (255, 255, 255), max(1, round(2 * s)), cv2.LINE_AA)


def _text(img, s, org, color, scale=0.55, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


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


def _draw_sliders(bar, sliders, y, k):
    """Draw `sliders` (dicts: label, lo, hi, value or None, text, enabled) side by side
    in a row starting at bar row y, sized for its width (k = width / UI_W). Sets each
    slider's "track" (x0, x1, y0, y1) in bar pixels."""
    pad, h = round(BTN_PAD * k), round(SLIDER_H * k)
    w = (bar.shape[1] - pad) // len(sliders)
    scale, thick, line = 0.55 * k, max(1, round(k)), max(2, round(4 * k))
    cy, text_y = y + h // 2, y + h // 2 + round(6 * k)
    for n, s in enumerate(sliders):
        x = pad + n * w
        color = (255, 255, 255) if s["enabled"] else (130, 130, 130)
        x0, x1 = x + round(80 * k), x + w - round(160 * k)
        s["track"] = (x0, x1, y, y + h)
        _text(bar, s["label"], (x, text_y), color, scale, thick)
        cv2.line(bar, (x0, cy), (x1, cy), (80, 80, 80), line)
        if s["value"] is not None:
            xv = round(x0 + (s["value"] - s["lo"]) / (s["hi"] - s["lo"]) * (x1 - x0))
            cv2.line(bar, (x0, cy), (xv, cy), (0, 170, 255) if s["enabled"] else (110, 110, 110), line)
            cv2.circle(bar, (xv, cy), round(9 * k), color, -1, cv2.LINE_AA)
        _text(bar, s["text"], (x1 + round(16 * k), text_y), color, scale, thick)


def _slider_value(s, x):
    """The slider's value at bar column x, clamped to its range."""
    x0, x1 = s["track"][:2]
    return round(s["lo"] + min(max((x - x0) / (x1 - x0), 0.0), 1.0) * (s["hi"] - s["lo"]))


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
    args = p.parse_args()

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
    # button clicked; quit: the QUIT button was clicked; sliders: this frame's grid
    # sliders, with their tracks; drag: [field, value] of the slider being dragged;
    # grid_sent: field -> (value, seq) of the last grid command per slider
    ui = dict(size=None, click=None, last=None, buttons=[], bar_y=None, pressed=None, quit=False,
              sliders=[], drag=None, grid_sent={})

    def send(op, label, **fields):
        seq = link.send(op, **fields)
        ui["last"] = (seq, label)
        return seq

    def on_mouse(event, x, y, flags, param):
        if ui["drag"] is not None:  # a slider follows the mouse until the button is let go
            s = next((s for s in ui["sliders"] if s["field"] == ui["drag"][0]), None)
            if s is not None and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
                ui["drag"][1] = _slider_value(s, x)
            if event == cv2.EVENT_LBUTTONUP:
                field, value = ui["drag"]
                ui["drag"] = None
                ui["grid_sent"][field] = (value, send("grid", f"grid {field} {value}", **{field: value}))
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if ui["bar_y"] is not None and y >= ui["bar_y"]:
            for s in ui["sliders"]:
                x0, x1, y0, y1 = s["track"]
                if s["enabled"] and x0 - 12 <= x <= x1 + 12 and y0 <= y - ui["bar_y"] < y1:
                    ui["drag"] = [s["field"], _slider_value(s, x)]
                    return
            for b in ui["buttons"]:
                x0, y0, x1, y1 = b["rect"]
                if x0 <= x < x1 and y0 <= y - ui["bar_y"] < y1 and b["enabled"]:
                    ui["pressed"] = (b["label"], time.time())
                    b["action"]()
            return
        if ui["size"] is None:
            return
        w, h = ui["size"]
        if 0 <= x < w and 0 <= y < h:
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
                if now - t_frame > VIDEO_STALE_S:
                    _text(frame, f"VIDEO STALE ({now - t_frame:.1f} s)", (10, frame.shape[0] - 15),
                          (0, 0, 255), 0.8)
            if ui["click"] is not None and now - ui["click"][2] < 1.0:
                cv2.drawMarker(frame, ui["click"][:2], (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
            # --- the robot gave up on a target (rod_servo --max-tries): a banner over the video
            alert = status.get("alert") if status else None
            if alert and link.status_time is not None and now - link.status_time < LINK_STALE_S:
                _alert_banner(frame, alert)

            # --- buttons, enabled from the robot's latest status
            k = frame.shape[1] / UI_W
            bar = np.zeros((round(BAR_H * k), frame.shape[1], 3), np.uint8)
            age = now - link.status_time if link.status_time is not None else None
            st = status if age is not None and age <= LINK_STALE_S else {}
            started = bool(st.get("started")) and st.get("rc") != "stop"
            teleop_on = st.get("mode") == "teleop"
            leader_ok = (streamer is not None and streamer.error is None and streamer.t is not None
                         and now - streamer.t <= 0.5)
            sel = st.get("selected")
            visible = set(st.get("visible") or [])
            ids = sorted(visible | ({sel} if sel is not None else set()))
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
                # the followed circle while out of view: "#2 ?", gray
                *[dict(label=f"#{i}" if i in visible else f"#{i} ?",
                       color=(0, 110, 0) if i in visible else (90, 90, 90),
                       enabled=started and not teleop_on, active=i == sel,
                       action=lambda i=i: send("select_id", f"select #{i}", id=i))
                  for i in ids],
                dict(label="RELEASE", color=(90, 90, 90), enabled=sel is not None, active=False,
                     action=lambda: send("release", "release")),
                dict(label="QUIT", color=(60, 60, 60), enabled=True, active=False, action=quit_,
                     right=True),
                dict(label="RESET WALL", color=(90, 90, 90), enabled=bool(st), active=False,
                     action=lambda: send("reset_wall", "reset wall"), right=True),
            ]
            pressed = ui["pressed"][0] if ui["pressed"] and now - ui["pressed"][1] < 0.2 else None
            _draw_buttons(bar, buttons, k, pressed)
            ui["buttons"], ui["bar_y"] = buttons, frame.shape[0]

            # --- grid sliders: only real.tag_servo reports a grid. Each shows the value
            # being dragged, then the one sent until it is acked, then the robot's.
            grid = st.get("grid")
            sliders = []
            for field, label, lo, hi in GRID_SLIDERS:
                sent = ui["grid_sent"].get(field)
                value = (ui["drag"][1] if ui["drag"] is not None and ui["drag"][0] == field else
                         sent[0] if sent is not None and sent[1] in link.pending() else
                         grid.get(field) if grid else None)
                locked = field == "spacing_mm" and bool(grid and grid.get("locked"))
                text = ("--" if value is None else f"{2 * value + 1}x{2 * value + 1}" if field == "half"
                        else f"{value} mm") + (" locked" if locked else "")
                sliders.append(dict(field=field, label=label, lo=lo, hi=hi, value=value, text=text,
                                    enabled=bool(grid) and not locked))
            _draw_sliders(bar, sliders, round((BTN_H + 2 * BTN_PAD) * k), k)
            ui["sliders"] = sliders

            # --- status lines
            y0, scale, thick = round((BTN_H + 2 * BTN_PAD + SLIDER_H) * k), 0.55 * k, max(1, round(k))

            def line(i, s, color):
                _text(bar, s, (round(10 * k), y0 + round((i * LINE_H + 18) * k)), color, scale, thick)

            if age is None:
                line1, color1 = f"link: no status from {args.link} yet", (0, 0, 255)
            elif age > LINK_STALE_S:
                line1, color1 = f"link: LOST (last status {age:.1f} s ago)", (0, 0, 255)
            else:  # the selected / visible circles are on the # buttons
                arm = ("RC STOP" if status.get("rc") == "stop" else
                       f"TELEOP ({status.get('teleop')}, max err {status.get('teleop_err')} deg)"
                       if status.get("mode") == "teleop" else
                       "STARTED" if status.get("started") else "STOPPED (START to start)")
                line1 = (f"link: ok  |  ARM: {arm}  |  path: {status.get('plan')}  |  "
                         f"wall: {'yes' if status.get('wall') else 'no'}")
                color1 = ((0, 0, 255) if status.get("rc") == "stop" else
                          (255, 255, 0) if status.get("mode") == "teleop" else
                          (0, 255, 0) if status.get("started") else (0, 165, 255))
            line(0, line1, color1)
            if ui["last"] is not None:
                seq, label = ui["last"]
                result = link.results.get(seq, "sent..." if seq in link.pending() else "?")
                last = f"last: {label} -> {result}"
            else:
                last = "START, then click a circle (on the video or its # button) to follow it"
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
