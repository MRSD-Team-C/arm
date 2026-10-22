"""Ground station for real.visual_servo's remote mode: watch the robot's
annotated camera video and pick the circle the arm should follow by clicking it.

Runs on the operator's computer; needs only OpenCV + numpy (no RealSense, and
no lerobot unless a leader arm is used). Start visual_servo on the robot
computer with --remote, then:

    # video over Herelink (robot HDMI/DP -> air unit -> ground unit RTSP)
    python -m real.ground_station --video rtsp://192.168.42.129:8554/fpv_stream --link udp:192.168.144.20:5005
    # video over IP (visual_servo --stream-port 8080)
    python -m real.ground_station --video http://<robot-ip>:8080/stream.mjpg --link udp:<robot-ip>:5005
    # with the SO-101 leader arm plugged in, for teleop (t)
    python -m real.ground_station --video rtsp://192.168.42.129:8554/fpv_stream --link udp:192.168.144.20:5005 --leader-port /dev/ttyACM0

Controls (in the window):
  s            start: the arm may follow a target from now on
  x / h        stop: release the target and return home now (pick again only
               after the next start)
  left click   follow the circle under the cursor (the robot picks the nearest
               circle and draws it thick green: that is the confirmation)
  digits       type a circle ID (Backspace deletes); Enter follows it
  r            release the target (the arm holds, then returns home; still started)
  w            drop the wall estimate and re-acquire it
  t            teleop (needs --leader-port, and start first): the arm follows the
               leader arm -- slowly until it has caught up with it, then at full
               speed. Hold the leader near the arm's pose shown in the video
               before pressing t, and keep it still while the arm aligns.
  a            back to auto: the arm holds, then returns home unless a circle is
               clicked (x stops and sends it home now)
  q / Esc      quit the ground station only -- the robot stops (target released,
               arm home) once it stops hearing heartbeats (--link-timeout-s)

The status bar under the video shows the link (age of the last status from
the robot), whether the arm is started, the followed and visible IDs, and each
command's outcome ("not started": press s first; "rc stop": the RC switch
says stop; "no leader arm data": the robot hears no leader frames). With
--leader-port, the leader arm's angles are streamed to the robot all the time
(~30 Hz; the robot uses them only in teleop), and the third line shows them.
"""

import argparse
import threading
import time

import cv2
import numpy as np

from real.remote_link import open_ground_link

WIN = "Ground station"
BAR_H = 90           # status bar under the video
LINK_STALE_S = 2.0   # status older than this: show the link as lost
VIDEO_STALE_S = 1.0  # newest video frame older than this: show it as stale


class LatestFrameReader:
    """Reads a video URL in a background thread and keeps only the newest frame,
    so a slow UI never watches an ever-growing backlog. Reconnects every retry_s."""

    def __init__(self, url, retry_s=1.0, timeout_ms=3000):
        self.url, self.retry_s, self.timeout_ms = url, retry_s, timeout_ms
        self._lock = threading.Lock()
        self._frame, self._t = None, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            # Bounded open/read, so a dead stream reconnects and close() can join.
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.timeout_ms,
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.timeout_ms])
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


def _text(img, s, org, color, scale=0.55):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="video URL, e.g. http://<robot-ip>:8080/stream.mjpg")
    p.add_argument("--link", required=True, help="command link, e.g. udp:<robot-ip>:5005")
    p.add_argument("--leader-port", default=None,
                   help="serial port of the SO-101 leader arm, for teleop (e.g. /dev/ttyACM0)")
    p.add_argument("--leader-id", default=None,
                   help="the leader arm's LeRobot calibration id (in calibration/lerobot/)")
    p.add_argument("--leader-hz", type=float, default=30.0, help="leader frames sent per second")
    args = p.parse_args()

    link = open_ground_link(args.link)
    streamer = None
    if args.leader_port:
        from real.teleop import LEADER_ID, LeaderArm, LeaderStreamer
        streamer = LeaderStreamer(LeaderArm(args.leader_port, args.leader_id or LEADER_ID), link, args.leader_hz)
    reader = LatestFrameReader(args.video)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    ui = dict(size=None, click=None, last=None)  # video (w, h) shown; (x, y, t) of the last click; (seq, label)

    def send(op, label, **fields):
        ui["last"] = (link.send(op, **fields), label)

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or ui["size"] is None:
            return
        w, h = ui["size"]
        if 0 <= x < w and 0 <= y < h:  # not on the status bar
            ui["click"] = (x, y, time.time())
            send("select_at", f"click ({x}, {y})", u=x / w, v=y / h)

    cv2.setMouseCallback(WIN, on_mouse)

    typed = ""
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

            # --- status bar
            bar = np.zeros((BAR_H, frame.shape[1], 3), np.uint8)
            age = now - link.status_time if link.status_time is not None else None
            if age is None:
                line1, color1 = f"link: no status from {args.link} yet", (0, 0, 255)
            elif age > LINK_STALE_S:
                line1, color1 = f"link: LOST (last status {age:.1f} s ago)", (0, 0, 255)
            else:
                sel = status.get("selected")
                state = ("none" if sel is None else
                         f"#{sel}" + ("" if status.get("target_visible") else " (not visible)"))
                arm = ("RC STOP" if status.get("rc") == "stop" else
                       f"TELEOP ({status.get('teleop')})" if status.get("mode") == "teleop" else
                       "STARTED" if status.get("started") else "STOPPED (s to start)")
                line1 = (f"link: ok  |  ARM: {arm}  |  target: {state}  |  "
                         f"visible: {status.get('visible') or 'none'}  |  path: {status.get('plan')}  |  "
                         f"wall: {'yes' if status.get('wall') else 'no'}")
                color1 = ((0, 0, 255) if status.get("rc") == "stop" else
                          (255, 255, 0) if status.get("mode") == "teleop" else
                          (0, 255, 0) if status.get("started") else (0, 165, 255))
            _text(bar, line1, (10, 24), color1)
            if ui["last"] is not None:
                seq, label = ui["last"]
                if seq is None:  # not sent: refused here
                    last = f"last: {label}"
                else:
                    result = link.results.get(seq, "sent..." if seq in link.pending() else "?")
                    last = f"last: {label} -> {result}"
            else:
                last = "s to start, then click a circle to follow it"
            keys = "s start  x stop+home  r release  w wall  t teleop  a auto  q quit"
            line2 = (f"{last}  |  id: {typed}_  |  {keys}" if typed else
                     f"{last}  |  {keys}  digits+Enter by ID")
            _text(bar, line2, (10, 50), (255, 255, 255))
            if streamer is None:
                line3, color3 = "leader arm: none (--leader-port for teleop)", (160, 160, 160)
            elif streamer.error is not None or streamer.t is None or now - streamer.t > 0.5:
                line3, color3 = f"leader arm: NOT READING ({streamer.error or 'no reading yet'})", (0, 0, 255)
            else:
                line3 = (f"leader arm: {streamer.rate:.0f} Hz  "
                         + "  ".join(f"{x:+.0f}" for x in streamer.q))
                color3 = (255, 255, 0) if status and status.get("mode") == "teleop" else (255, 255, 255)
            _text(bar, line3, (10, 76), color3)
            cv2.imshow(WIN, np.vstack([frame, bar]))

            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if ord("0") <= key <= ord("9"):
                typed = (typed + chr(key))[:3]
            elif key in (8, 127):  # Backspace / Delete
                typed = typed[:-1]
            elif key in (10, 13, 141) and typed:  # Enter, keypad Enter
                tid, typed = int(typed), ""
                if tid == 0:
                    send("release", "release")
                else:
                    send("select_id", f"select #{tid}", id=tid)
            elif key == ord("s"):
                send("start", "start")
            elif key in (ord("x"), ord("h")):
                send("stop", "stop + home")
            elif key == ord("r"):
                send("release", "release")
            elif key == ord("w"):
                send("reset_wall", "reset wall")
            elif key == ord("t"):
                if streamer is None:
                    ui["last"] = (None, "teleop: no leader arm (start with --leader-port)")
                else:
                    send("mode", "teleop", mode="teleop")
            elif key == ord("a"):
                send("mode", "auto", mode="auto")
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
