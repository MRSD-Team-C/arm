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
    # record the window (video + buttons) to logs/ground-<time>.mp4, on this computer
    python -m real.ground_station --record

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
  QUIT         quit the ground station only (also q / Esc) -- the robot stops
               (target released, arm home) once it stops hearing heartbeats
               (--link-timeout-s)
  click on the video   follow the board point under the cursor -- or the circle
               within 40 px of it (rod_servo); the nearest circle (visual_servo,
               tag_servo). The robot draws the target: that is the confirmation.
               Not while the video is stale: the robot would pick from what it
               sees now, not from the frozen picture

The status lines under the buttons show the link (age of the last status from
the robot), whether the arm is started, its path (with the followed target's
number) and wall, and the last command's outcome ("not started": START first; "rc stop": the RC switch
says stop; "no leader arm data": the robot hears no leader frames). With
--leader-port, the leader arm's angles are streamed to the robot all the time
(~30 Hz; the robot uses them only in teleop), and the third line shows them.

--record [DIR]: the window as shown (video + buttons) into DIR/ground-<time>.mp4
(real.video_stream.Mp4Recorder, encoded here: nothing on the robot), and next to
it ground-<time>.jsonl: the robot's run log as it arrives over the link (rod_servo's
plan log: plans, targets, states, perf; each with t_rx, its arrival time here), the
video's start (t0), each command sent and each change of the robot's status, all
on this computer's clock. tools.bench_plan stats summarizes it, with each target's
time in the video; tools.bench_plan run --from replays its plans.
"""

import argparse
import json
import os
import signal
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
BAR_H = BTN_H + 2 * BTN_PAD + 3 * LINE_H + 6   # buttons + 3 status lines
LINK_STALE_S = 2.0   # status older than this: show the link as lost
VIDEO_STALE_S = 1.0  # newest video frame older than this: show it as stale
# What the camera sees ahead this close to the arm's base (m; rod_servo's ahead_m, from the
# depth alone, Calibration.depth_ahead_m; 0 = no depth there: closer than the camera's
# minimum range, or the lens covered): the "TOO CLOSE" banner -- a warning only, the
# robot does nothing about it. Measured with tools/measure_wall_distance.py. None: no warning.
NEAR_WALL_M = 0.301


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
    p.add_argument("--record", metavar="DIR", nargs="?", const="logs", default=None,
                   help="record the window to DIR/ground-<time>.mp4 (default DIR: logs), the robot's run log "
                        "and the events to .jsonl")
    p.add_argument("--record-fps", type=float, default=30.0,
                   help="--record video frames per second at most (0: no video, the log only)")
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
    recorder, rec_log, rec_last, video_logged = None, None, None, False   # rec_last: status fields last logged
    if args.record is not None:
        from real.video_stream import Mp4Recorder
        os.makedirs(args.record, exist_ok=True)
        base = os.path.join(args.record, time.strftime("ground-%Y%m%d-%H%M%S"))
        if args.record_fps > 0:
            recorder = Mp4Recorder(base + ".mp4", fps=args.record_fps, width=10 ** 6)   # as shown
        rec_log = open(base + ".jsonl", "a", buffering=1)
        print(f"recording: " + (f"{base}.mp4 ({recorder.codec}), " if recorder else "") + f"log {base}.jsonl")
        link.log_sink = lambda rec: rec_log.write(json.dumps({"t_rx": round(time.time(), 3), **rec}) + "\n")

    def record(rec):
        if rec_log is not None:
            rec_log.write(json.dumps({"t": round(time.time(), 3), "src": "ground", **rec}) + "\n")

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
        record(dict(kind="command", op=op, label=label, **fields))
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

    def interrupt(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGHUP):   # killed, the terminal closed: finish the recording too
        signal.signal(sig, interrupt)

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
            shown = np.vstack([frame, bar])
            cv2.imshow(WIN, shown)
            if recorder is not None:
                recorder.publish(shown)
                if not video_logged and recorder.t0 is not None:
                    record(dict(kind="video", path=recorder.path, t0=recorder.t0, codec=recorder.codec))
                    video_logged = True
            if rec_log is not None:
                fields = {k: st.get(k) for k in ("plan", "selected", "started", "mode", "alert")}
                if fields != rec_last:
                    record(dict(kind="status", **fields))
                    rec_last = fields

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
        if recorder is not None:
            recorder.close()
            print(f"recorded {recorder.frames} frames: {recorder.path}")
        if rec_log is not None:
            rec_log.close()


if __name__ == "__main__":
    main()
