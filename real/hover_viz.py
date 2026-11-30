"""Watch the drone's wall hover live on the ground station: is the correction right?

real.wall_hover (on the Jetson, best with --dry-run: PX4 is only read, the pilot flies in
Position mode) streams, for every camera frame, along the wall frame (fwd = into the wall,
right, down):
  dev   how far the vehicle is off the hold point, by PX4 (its position since the loops started)
  cam   the same, by the camera (tag + depth wall)
  cmd   the correction the PIDs command (what the setpoint adds to the vehicle's position)
This window draws them: the vehicle (blue dot) and the camera's estimate of it (orange ring)
around the hold point, from behind (right / down) and from above (right / fwd), with the
correction as an arrow -- green when it points back against the offset, red when not --; the
last 10 s per axis (offset and command: mirror images when it's right); and the share of frames
with the command against the offset, while the vehicle is more than 1.5 cm off.

Its own window, its own process: nothing here can disturb rod_servo, the ground station or the
control. Over Herelink's IP link, like the ground station's command link: it subscribes to
wall_hover's --viz-port (5008) once a second; wall_hover answers to wherever that came from.

    conda activate lerobot
    python -m real.hover_viz                                    # the drone (192.168.144.20:5008)
    python -m real.hover_viz --host 127.0.0.1                   # wall_hover on this computer (SITL)
    python -m real.hover_viz --replay logs/hover-20261122-150000.jsonl      # a wall_hover --log, as it flew
    python -m real.hover_viz --replay LOG --record demo.mp4 --headless      # to a video, no window

Keys: q / Esc quit, f full screen; replay: space pause, r restart, [ ] slower / faster.
"""

import argparse
import json
import math
import socket
import time
from collections import deque

import cv2
import numpy as np

from real.wall_hover import VIZ_PORT, rot_ned_body, viz_from_record

WIN = "wall hover -- live"
W, H = 1280, 800    # drawn at this size; the top BANNER_H rows (no banner any more) are cropped off
BANNER_H = 44
OUT_H = H - BANNER_H   # what the window and --record show
FPS = 30
HIST_S = 10.0       # the strip charts
TRAIL_S = 3.0       # the vehicle's trail in the views
JUDGE_M = 0.015     # off by more than this: is the command against the offset?
JUDGE = {"by": "px4"}   # whose offset the command is judged against: "px4" (dev) or "camera" (cam)


def ref(f):
    """The offset the command is judged against (and the arrow starts from): PX4's, or the camera's
    (--judge camera, or no PX4 position)."""
    if f is None:
        return None
    if JUDGE["by"] == "px4" and f.get("dev") is not None:
        return f["dev"]
    return f.get("cam")
AXES = ("fwd", "right", "down")

# BGR, dark surface (the reference palette's dark steps)
BG = (25, 26, 26)
PANEL = (38, 40, 40)
GRID = (70, 72, 72)
INK = (236, 239, 240)
INK2 = (183, 194, 195)
MUTED = (120, 125, 125)
C_DEV = (229, 135, 57)     # blue: PX4
C_CAM = (38, 89, 217)      # orange: the camera
C_OK = (112, 158, 25)      # aqua-green: correction against the offset
C_BAD = (103, 103, 230)    # red: not
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _txt(img, s, org, color=INK, scale=0.55, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def _txt_w(s, scale=0.55, thick=1):
    return cv2.getTextSize(s, FONT, scale, thick)[0][0]


def _ok(x):
    return x is not None and all(v is not None and math.isfinite(v) for v in x)


# ------------------------------------------------------------ sources


class LiveSource:
    """wall_hover over UDP: subscribe every second, take whatever comes back."""

    def __init__(self, host, port):
        self.dest = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 0))
        self.sock.setblocking(False)
        self.t_sub = -math.inf
        self.t_rx = None
        self.err = None

    def poll(self):
        now = time.time()
        if now - self.t_sub >= 1.0:
            try:
                self.sock.sendto(b'{"sub": 1}', self.dest)
                self.err = None
            except OSError as e:   # no route (the Herelink route gone?)
                self.err = str(e)
            self.t_sub = now
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                continue
            try:
                f = json.loads(data)
            except ValueError:
                continue
            if isinstance(f, dict) and "t" in f:
                out.append(f)
                self.t_rx = now
        return out

    def age(self, now):
        return None if self.t_rx is None else now - self.t_rx

    def waiting(self):
        s = f"waiting for wall_hover at {self.dest[0]}:{self.dest[1]} (is it running, with --viz-port?)"
        return s + (f" -- {self.err}" if self.err else "")


def legacy_frames(recs):
    """Frames from a log written before the control internals were logged (no "ctl": err_mm, cmd_frd,
    sp, pos only), approximately:
      cam   -err_mm (the controller's errors: depth from the depth reference, the tag along the wall's
            in-plane axes; deadbanded)
      cmd   cmd_frd (setpoint - position, body FRD: the wall frame if the camera looks square at the wall)
      dev   PX4's position since the loops started, in body FRD -- the heading fitted per session from
            (setpoint - position) in NED against cmd_frd; the hold point moved along fwd as d_ref ramped.
            None where PX4's position never changed (--mavlink none: a vehicle standing still)."""
    sess = {}
    for r in recs:
        if r.get("state") == "active" and r.get("session") is not None:
            sess.setdefault(r["session"], []).append(r)
    info = {}
    for sid, act in sess.items():
        num = den = 0.0
        for r in act:
            if r.get("sp") and r.get("pos") and r.get("cmd_frd"):
                n = np.subtract(r["sp"][:2], r["pos"][:2])
                b = np.asarray(r["cmd_frd"][:2], float)
                num += b[0] * n[1] - b[1] * n[0]
                den += float(b @ n)
        pos = np.array([r["pos"] for r in act if r.get("pos")], float)
        first = next((r for r in act if r.get("pos")), None)
        info[sid] = dict(yaw=math.atan2(num, den) if (num or den) else None,
                         pos_ok=len(pos) > 1 and float(np.ptp(pos, axis=0).max()) > 0.0,
                         hold=None if first is None else np.asarray(first["pos"], float),
                         d0=act[0].get("d_ref"))
    out = []
    for r in recs:
        note = r.get("note") or ""
        if note.startswith("DRY cmd"):
            note = note.split("; ", 1)[1] if "; " in note else ""
        f = dict(t=r["t"], state=r.get("state"), dry=r.get("dry"), px4=r.get("px4"), session=r.get("session"),
                 note=note, reason=r.get("reason") or "", d=r.get("d"), d_ref=r.get("d_ref"),
                 dev=None, cam=None, cmd=None, yaw_deg=None)
        k = info.get(r.get("session"))
        if r.get("state") == "active" and k is not None:
            if r.get("err_mm"):
                f["cam"] = [None if e is None else -e / 1e3 for e in r["err_mm"]]
            if r.get("cmd_frd"):
                f["cmd"] = list(r["cmd_frd"])
            if k["pos_ok"] and k["yaw"] is not None and r.get("pos") and k["hold"] is not None:
                dev = rot_ned_body(0.0, 0.0, k["yaw"]).T @ (np.asarray(r["pos"], float) - k["hold"])
                if r.get("d_ref") is not None and k["d0"] is not None:
                    dev[0] += r["d_ref"] - k["d0"]
                f["dev"] = dev.tolist()
        out.append(f)
    return out


class ReplaySource:
    """A wall_hover --log, played back at its own pace (speed x)."""

    def __init__(self, path):
        recs = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("header") or "t" not in r:
                    continue
                recs.append(r)
        self.legacy = bool(recs) and not any("ctl" in r for r in recs)
        # logs from before pos_click was logged: PX4's position at each session's click is the first record
        # of the session that isn't "off" (the controller's _start)
        click = {}
        for r in recs:
            s = r.get("session")
            if s is not None and s not in click and r.get("state") not in (None, "off") and r.get("pos"):
                click[s] = r["pos"]
        for r in recs:
            h = (r.get("ctl") or {}).get("hold")
            if h is not None and h.get("pos_click") is None and r.get("session") in click:
                h["pos_click"] = click[r["session"]]
        self.frames = legacy_frames(recs) if self.legacy else [viz_from_record(r) for r in recs]
        if not self.frames:
            raise SystemExit(f"{path}: no records")
        self.t0 = self.frames[0]["t"]
        self.t_end = self.frames[-1]["t"]
        self.i = 0
        self.path = path

    def restart(self):
        self.i = 0

    def poll(self, t_log):
        out = []
        while self.i < len(self.frames) and self.frames[self.i]["t"] <= t_log:
            out.append(self.frames[self.i])
            self.i += 1
        return out


# ------------------------------------------------------------ drawing


class View:
    """A square view of two wall axes around the hold point: h (screen right) and v (screen down, or
    up when flip), +-range m."""

    def __init__(self, x, y, size, h, v, flip, title, rng):
        self.x, self.y, self.size, self.h, self.v, self.flip, self.title = x, y, size, h, v, flip, title
        self.c = np.array([x + size / 2, y + size / 2 + 12])
        self.s = (size / 2 - 22) / rng
        self.rng = rng

    def px(self, p):
        """Wall-frame vector -> pixel (clipped to the view)."""
        d = np.array([p[self.h], -p[self.v] if self.flip else p[self.v]], dtype=float)
        d = np.clip(d, -self.rng * 1.05, self.rng * 1.05)
        return tuple(np.round(self.c + d * self.s).astype(int))

    def draw_frame(self, img, top_label=None):
        x, y, s = self.x, self.y, self.size
        cv2.rectangle(img, (x, y), (x + s, y + s + 24), PANEL, -1)
        _txt(img, self.title, (x + 10, y + 22), INK, 0.6, 1)
        c = tuple(np.round(self.c).astype(int))
        for cm in (5, 10, 15, 20, 25, 30):
            r = int(round(cm / 100 * self.s))
            if cm / 100 > self.rng + 1e-6:
                break
            cv2.circle(img, c, r, GRID, 1, cv2.LINE_AA)
            _txt(img, f"{cm} cm", (c[0] + int(r * 0.71) + 3, c[1] - int(r * 0.71) - 3), MUTED, 0.38)
        cv2.drawMarker(img, c, INK2, cv2.MARKER_CROSS, 26, 1, cv2.LINE_AA)
        _txt(img, "hold point", (c[0] + 8, c[1] + 18), MUTED, 0.42)
        if top_label:
            yy = y + 36
            cv2.line(img, (x + 12, yy), (x + s - 12, yy), INK2, 3)
            for xx in range(x + 16, x + s - 12, 14):
                cv2.line(img, (xx, yy), (xx - 8, yy - 8), INK2, 1)
            _txt(img, top_label, (x + s - 12 - _txt_w(top_label, 0.45), yy + 18), INK2, 0.45)

    def draw(self, img, trail, f):
        pts = [self.px(d) for d in trail if _ok_pair(d, self)]
        for i in range(1, len(pts)):
            a = 0.25 + 0.75 * i / len(pts)
            col = tuple(int(BG_PANEL_MIX(c, a)) for c in C_DEV)
            cv2.line(img, pts[i - 1], pts[i], col, 2, cv2.LINE_AA)
        if f is None:
            return
        dev, cam, cmd = f.get("dev"), f.get("cam"), f.get("cmd")
        if _ok_pair(cam, self):
            cv2.circle(img, self.px(cam), 13, C_CAM, 2, cv2.LINE_AA)
        if _ok_pair(dev, self):
            cv2.circle(img, self.px(dev), 8, C_DEV, -1, cv2.LINE_AA)
        r = ref(f)
        if _ok_pair(r, self):
            p = self.px(r)
            if _ok_pair(cmd, self):
                d2 = np.array([r[self.h], r[self.v]])
                c2 = np.array([cmd[self.h], cmd[self.v]])
                end = (np.array(r, float) + np.array(cmd, float)).tolist()
                q = self.px(end)
                if np.linalg.norm(c2) * self.s >= 4:
                    col = judge_color(d2, c2)
                    cv2.arrowedLine(img, p, q, col, 4, cv2.LINE_AA, tipLength=0.22)


def BG_PANEL_MIX(c, a):   # noqa: N802 -- a colour channel faded toward the panel
    return PANEL[0] + (c - PANEL[0]) * a


def _ok_pair(p, view):
    return p is not None and p[view.h] is not None and p[view.v] is not None


def judge(dev, cmd):
    """+1: the command points back against the offset; -1: it doesn't; 0: too close to tell (or none)."""
    n_d, n_c = np.linalg.norm(dev), np.linalg.norm(cmd)
    if n_d < JUDGE_M or n_c < 1e-4:
        return 0
    return 1 if float(np.dot(cmd, -dev)) / (n_d * n_c) > 0.5 else -1


def judge_color(dev, cmd):
    j = judge(dev, cmd)
    return C_OK if j > 0 else C_BAD if j < 0 else INK2


def controlled(f, k):
    """Axis k was controlled in this frame: the camera measured it (else the controller held it: no command)."""
    cam = f.get("cam")
    return cam is not None and cam[k] is not None


def agreement(hist):
    """Per axis and overall: (frames with the command against the offset, frames judged), where the
    vehicle was more than JUDGE_M off on that axis."""
    per = []
    for k in range(3):
        n = good = 0
        for f in hist:
            d, c = ref(f), f.get("cmd")
            if d is None or c is None or d[k] is None or c[k] is None or abs(d[k]) < JUDGE_M or not controlled(f, k):
                continue
            n += 1
            good += (c[k] * d[k] < 0)
        per.append((good, n))
    return per


def residuals(hist):
    """rms of the offset, and of what would be left of it after the command (offset + command: where the
    vehicle would be if PX4 flew the correction), over the history: per axis and pooled. None: no data."""
    out, o_all, r_all = {}, [], []
    for k in range(3):
        o, r = [], []
        for f in hist:
            d, c = ref(f), f.get("cmd")
            if d is None or c is None or d[k] is None or c[k] is None or not controlled(f, k):
                continue
            o.append(d[k])
            r.append(d[k] + c[k])
        out[k] = (float(np.sqrt(np.mean(np.square(o)))), float(np.sqrt(np.mean(np.square(r))))) if o else None
        o_all += o
        r_all += r
    out["all"] = (float(np.sqrt(np.mean(np.square(o_all)))), float(np.sqrt(np.mean(np.square(r_all))))) \
        if o_all else None
    return out


def strip(img, x, y, w, h, hist, t_now, k, rng):
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
    cy = y + h // 2
    cv2.line(img, (x + 70, cy), (x + w - 8, cy), GRID, 1)
    _txt(img, AXES[k], (x + 10, cy + 6), INK, 0.6)
    _txt(img, f"+{rng * 100:.0f} cm", (x + 74, y + 13), MUTED, 0.38)
    _txt(img, f"-{rng * 100:.0f} cm", (x + 74, y + h - 5), MUTED, 0.38)
    _txt(img, f"-{HIST_S:.0f} s", (x + 74 + 50, y + h - 5), MUTED, 0.38)
    _txt(img, "now", (x + w - 36, y + h - 5), MUTED, 0.38)
    x0, x1 = x + 70, x + w - 8
    sx = (x1 - x0) / HIST_S
    sy = (h / 2 - 4) / rng

    def pts(key, sign=1.0):
        out = []
        for f in hist:
            v = f.get(key)
            if v is None or v[k] is None:
                if len(out) > 1:
                    yield out
                out = []
                continue
            px = x0 + (f["t"] - (t_now - HIST_S)) * sx
            py = cy - np.clip(sign * v[k], -rng, rng) * sy
            out.append((int(round(px)), int(round(py))))
        if len(out) > 1:
            yield out
    for seg in pts("cmd"):
        cv2.polylines(img, [np.array(seg, np.int32)], False, C_OK, 2, cv2.LINE_AA)
    for seg in pts("cam"):
        cv2.polylines(img, [np.array(seg, np.int32)], False, C_CAM, 1, cv2.LINE_AA)
    for seg in pts("dev"):
        cv2.polylines(img, [np.array(seg, np.int32)], False, C_DEV, 2, cv2.LINE_AA)


def render(hist, latest, banner, age, rng, info, strip_rng):
    img = np.full((H, W, 3), BG, np.uint8)
    # --- status line (the top of what is shown: the rows above it are cropped off)
    f = latest
    if f is None:
        cv2.rectangle(img, (0, 44), (W, 72), PANEL, -1)
        _txt(img, banner, (16, 64), INK2, 0.52)
    if f is not None:
        tag = f.get("cam") is not None and f["cam"][1] is not None
        wall = f.get("cam") is not None and f["cam"][0] is not None
        st = f"{f.get('state')}   PX4 {f.get('px4') or '--'}"
        if f.get("state") not in (None, "off"):
            st += f"   tag {'ok' if tag else 'LOST'}   depth {'ok' if wall else 'LOST'}"
        st += f"   {age * 1e3:.0f} ms" if age is not None else ""
        stale = age is not None and age > 1.0
        if stale:
            st = f"NO DATA FOR {age:.0f} s   " + st
        cv2.rectangle(img, (0, 44), (W, 72), (60, 30, 30) if stale else PANEL, -1)
        _txt(img, st, (16, 64), INK if not stale else (150, 150, 255), 0.52)
        if info:
            _txt(img, info, (W - 16 - _txt_w(info, 0.45), 64), MUTED, 0.45)
    # --- views
    t_now = hist[-1]["t"] if hist else 0.0
    trail = [h.get("dev") for h in hist if h["t"] >= t_now - TRAIL_S]
    size = 380
    front = View(16, 82, size, 1, 2, False, "From behind (right / down)", rng)
    top = View(16 + size + 16, 82, size, 1, 0, True, "From above (right / fwd)", rng)
    d_ref = f.get("d_ref") if f else None
    front.draw_frame(img)
    top.draw_frame(img, "WALL" + (f"  (hold {d_ref:.2f} m)" if d_ref else ""))
    front.draw(img, trail, f)
    top.draw(img, trail, f)
    # --- right panel
    x = 16 + 2 * (size + 16)
    pw = W - x - 16
    cv2.rectangle(img, (x, 82), (x + pw, 82 + size + 24), PANEL, -1)
    ag = agreement(hist)
    g = sum(a for a, _ in ag)
    n = sum(b for _, b in ag)
    rs = residuals(hist)
    by = "by PX4" if JUDGE["by"] == "px4" and f is not None and f.get("dev") is not None else "as the camera sees it"
    _txt(img, f"off the hold point, rms over the last {HIST_S:.0f} s ({by})", (x + 14, 110), INK2, 0.5)
    _txt(img, "now  ->  after the correction command", (x + 14, 130), MUTED, 0.42)
    if rs["all"] is not None:
        r0, r1 = rs["all"]
        a = f"{r0 * 100:.1f}"
        _txt(img, a, (x + 14, 186), INK, 1.5, 3)
        xa = x + 14 + _txt_w(a, 1.5, 3) + 14
        cv2.arrowedLine(img, (xa, 172), (xa + 40, 172), MUTED, 3, cv2.LINE_AA, tipLength=0.35)
        b = f"{r1 * 100:.1f} cm"
        _txt(img, b, (xa + 56, 186), C_OK if r1 <= 0.5 * r0 else C_BAD if r1 >= r0 else INK, 1.5, 3)
        red = (1.0 - r1 / r0) * 100 if r0 > 1e-6 else 0.0
        line = f"{red:+.0f}%".replace("+", "-", 1) if red >= 0 else f"+{-red:.0f}%"
        if n:
            line += f"     direction right in {100.0 * g / n:.0f}% of frames > {JUDGE_M * 100:.1f} cm off"
        _txt(img, line, (x + 14, 214), INK2, 0.45)
    elif f is None or f.get("state") in (None, "off"):
        _txt(img, "press HOVER", (x + 14, 186), MUTED, 1.1, 2)
        _txt(img, "in the ground station (wall_hover --dry-run)", (x + 14, 212), MUTED, 0.42)
    else:
        _txt(img, "--", (x + 14, 186), MUTED, 1.6, 3)
    yy = 240
    for k in range(3):
        d = ref(f)
        c = f.get("cmd") if f else None
        dk = None if d is None or d[k] is None else d[k] * 100
        ck = None if c is None or c[k] is None else c[k] * 100
        _txt(img, AXES[k], (x + 14, yy), INK, 0.55)
        if rs[k] is not None:
            r0, r1 = rs[k]
            _txt(img, f"{r0 * 100:.1f}  ->  {r1 * 100:.1f} cm rms", (x + 80, yy), INK2, 0.5)
        else:
            _txt(img, "--", (x + 80, yy), INK2, 0.5)
        if dk is not None and ck is not None:
            line = f"now off {dk:+5.1f}   cmd {ck:+5.1f}   ->  {dk + ck:+5.1f} cm"
            col = INK2
            if abs(dk) >= JUDGE_M * 100:
                col = C_OK if abs(dk + ck) <= 0.5 * abs(dk) else C_BAD if abs(dk + ck) >= abs(dk) else INK
        else:
            line, col = "now off   --", INK2
        _txt(img, line, (x + 14, yy + 22), col, 0.5)
        yy += 50
    yy += 4
    if f is not None and f.get("d") is not None:
        _txt(img, f"wall {f['d']:.3f} m" + (f" -> {f['d_ref']:.3f} m" if f.get("d_ref") else ""),
             (x + 14, yy), INK2, 0.48)
    if f is not None and f.get("yaw_deg") is not None:
        _txt(img, f"yaw {f['yaw_deg']:+.1f} deg from the click", (x + 14, yy + 20), INK2, 0.48)
    # legend
    ly = 82 + size + 24 - 60
    cv2.circle(img, (x + 22, ly), 7, C_DEV, -1, cv2.LINE_AA)
    _txt(img, "vehicle, by PX4", (x + 36, ly + 5), INK2, 0.45)
    cv2.circle(img, (x + 22, ly + 22), 10, C_CAM, 2, cv2.LINE_AA)
    _txt(img, "vehicle, by the camera", (x + 36, ly + 27), INK2, 0.45)
    cv2.arrowedLine(img, (x + 12, ly + 44), (x + 32, ly + 44), C_OK, 3, cv2.LINE_AA, tipLength=0.4)
    _txt(img, "correction command", (x + 36, ly + 49), INK2, 0.45)
    # note
    if f is not None and (f.get("note") or (f.get("state") == "off" and f.get("reason"))):
        note = f.get("note") or f.get("reason")
        _txt(img, note[:150], (16, 82 + size + 44), (120, 200, 255), 0.45)
    # --- strips
    y0 = 82 + size + 56
    sh = (H - y0 - 16 - 2 * 6) // 3
    for k in range(3):
        strip(img, 16, y0 + k * (sh + 6), W - 32, sh, hist, t_now, k, strip_rng)
    lx = W - 560
    _txt(img, "off the hold point:", (lx, y0 - 4), INK2, 0.42)
    cv2.line(img, (lx + 140, y0 - 8), (lx + 164, y0 - 8), C_DEV, 2)
    _txt(img, "by PX4", (lx + 170, y0 - 4), INK2, 0.42)
    cv2.line(img, (lx + 240, y0 - 8), (lx + 264, y0 - 8), C_CAM, 1)
    _txt(img, "by the camera", (lx + 270, y0 - 4), INK2, 0.42)
    cv2.line(img, (lx + 400, y0 - 8), (lx + 424, y0 - 8), C_OK, 2)
    _txt(img, "correction command", (lx + 430, y0 - 4), INK2, 0.42)
    return img[BANNER_H:]


# ------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="192.168.144.20", help="the Jetson (wall_hover)")
    ap.add_argument("--port", type=int, default=VIZ_PORT, help="wall_hover's --viz-port")
    ap.add_argument("--replay", metavar="LOG", default=None, help="play a wall_hover --log instead")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed")
    ap.add_argument("--start", type=float, default=0.0, help="replay: start this many s into the log")
    ap.add_argument("--end", type=float, default=None, help="replay: stop this many s into the log")
    ap.add_argument("--range-cm", type=float, default=15.0, help="the views' half width")
    ap.add_argument("--judge", choices=("px4", "camera"), default="px4",
                    help="judge the command against the offset by PX4 (the drone moved), or as the camera sees "
                         "it (the board moved: PX4 sees nothing); camera also where PX4 has no position")
    ap.add_argument("--strip-cm", type=float, default=10.0, help="the strip charts' half height")
    ap.add_argument("--record", metavar="MP4", default=None, help="also write the window to a video")
    ap.add_argument("--headless", action="store_true", help="replay: no window, as fast as it renders")
    ap.add_argument("--snap", action="append", default=[], metavar="T:PNG",
                    help="replay: save the window at T s into the log to PNG (repeatable)")
    args = ap.parse_args()
    rng = args.range_cm / 100.0
    JUDGE["by"] = args.judge
    if args.headless and not args.replay:
        ap.error("--headless needs --replay")
    snaps = sorted((float(s.split(":", 1)[0]), s.split(":", 1)[1]) for s in args.snap)

    src = ReplaySource(args.replay) if args.replay else LiveSource(args.host, args.port)
    if args.replay and args.end is not None:
        src.frames = [fr for fr in src.frames if fr["t"] - src.t0 <= args.end]
        src.t_end = src.frames[-1]["t"]
    hist = deque()
    latest = None
    writer = None
    if args.record:
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, OUT_H))
    if not args.headless:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, W, OUT_H)
    speed, paused, full = args.speed, False, False
    t_log = (src.t0 + args.start) if args.replay else None
    if args.replay and args.start > 0:
        for fr in src.poll(t_log):
            hist.append(fr)
            latest = fr
    t_wall = time.monotonic()
    try:
        while True:
            now = time.time()
            if args.replay:
                if args.headless:
                    dt = 1.0 / FPS
                else:
                    m = time.monotonic()
                    dt, t_wall = m - t_wall, m
                if not paused:
                    t_log += dt * speed
                new = src.poll(t_log)
                age = None if latest is None else max(t_log - latest["t"], 0.0)
                info = f"replay {t_log - src.t0:5.1f} / {src.t_end - src.t0:.0f} s  x{speed:g}" + \
                       ("  PAUSED" if paused else "")
            else:
                new = src.poll()
                age = src.age(now)
                info = f"{args.host}:{args.port}"
            for fr in new:
                if latest is not None and fr.get("session") != latest.get("session"):
                    hist.clear()   # a new HOVER: a new hold point
                hist.append(fr)
                latest = fr
            while hist and hist[0]["t"] < hist[-1]["t"] - HIST_S:
                hist.popleft()
            img = render(list(hist), latest, src.waiting() if not args.replay else "", age, rng, info,
                         args.strip_cm / 100.0)
            if writer is not None:
                writer.write(img)
            while snaps and args.replay and t_log - src.t0 >= snaps[0][0]:
                cv2.imwrite(snaps[0][1], img)
                print(f"snap: {snaps[0][1]}")
                snaps.pop(0)
            if args.replay and t_log > src.t_end + 1.0 and (args.headless or paused):
                break
            if args.headless:
                continue
            cv2.imshow(WIN, img)
            k = cv2.waitKey(max(1, int(1000 / FPS - (time.time() - now) * 1000))) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("f"):
                full = not full
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            if args.replay:
                if k == ord(" "):
                    paused = not paused
                elif k == ord("r"):
                    src.restart()
                    hist.clear()
                    latest = None
                    t_log = src.t0
                elif k == ord("]"):
                    speed = min(speed * 2, 16.0)
                elif k == ord("["):
                    speed = max(speed / 2, 0.125)
                if t_log > src.t_end + 1.0:
                    paused = True
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
            print(f"video: {args.record}")
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
