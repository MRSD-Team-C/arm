"""rod_servo's side of the drone's wall hover (real.wall_hover runs the PIDs and talks to PX4).

HOVER (ground station op hover_on, or `h` in rod_servo's window) starts a session:
the tag of the target wall nearest the image centre in this frame is the reference --
its centre (board frame), and where it is in the camera at that moment. From then on,
every camera frame sends wall_hover (UDP 127.0.0.1:--hover-port) where that board point
is now and the wall plane fit to the depth (rod_servo's WallTracker), both in the
camera's optical frame (metric). The board point comes from the board pose rod_servo
uses for the arm: the whole board's PnP (all visible tags), jump-filtered (PoseFilter)
and laid onto the depth wall (snap_to_wall) -- so the reference is taken the same way,
on the first such pose after the click. HOVER OFF, or the ground station's link going down,
ends it; wall_hover answers with its state, which ends the session too when it gives up
(a failsafe, or the pilot taking over).

The arm is not involved: it goes on with its own target whatever the drone does.
"""

import json
import socket
import time

import numpy as np

STATUS_TIMEOUT_S = 2.0   # no answer from wall_hover this long after HOVER: it isn't running


def central_depth(depth_m):
    """The median depth (m) of the image's central third, along the optical axis; 0.0 where it
    has almost no readings (closer than the D435's minimum range, or the lens covered)."""
    h, w = depth_m.shape
    roi = depth_m[h // 3:2 * h // 3:4, w // 3:2 * w // 3:4]
    z = roi[roi > 0]
    return float(np.median(z)) if z.size >= roi.size // 5 else 0.0


class HoverLink:
    def __init__(self, port, log=print):
        self.dest = ("127.0.0.1", port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.setblocking(False)
        self.log = log
        self.session = 0
        self.engage = False
        self.ref = None            # dict(tag_id, x (board frame), cam (camera frame at the click), uv (pixel))
        self.status = None         # wall_hover's newest answer
        self.t_status = None
        self.t_engage = None
        self.seen_active = False   # wall_hover took this session over (left "off" for it)
        self.ended = None          # (why, time) the last session ended, for the ground station
        self.tag_cam = None        # this frame's reference point (camera frame), for the overlay

    # --- commands

    def start(self, dets, corners, w, h):
        """HOVER: the reference is the board tag nearest the image centre (its place in the camera is
        taken on the next board pose, in send()). Returns "ok" or why not."""
        board = [d for d in dets if d.id in corners]
        if not board:
            return "board not visible"
        c = np.array([w / 2.0, h / 2.0])
        d = min(board, key=lambda d: float(np.linalg.norm(d.corners.mean(axis=0) - c)))
        self.session += 1
        self.engage, self.seen_active, self.ended = True, False, None
        self.ref = dict(tag_id=d.id, x=corners[d.id].mean(axis=0), cam=None)   # x: tag centre, board frame
        self.t_engage = time.time()
        self.log(f"HOVER: session {self.session}, holding tag #{d.id} where it is now")
        return "ok"

    def stop(self, why):
        if self.engage:
            self.log(f"HOVER off: {why}")
            self.engage = False
            self.ended = (why, time.time())

    # --- per frame

    def send(self, now, frame, wall, calib, depth_m):
        """This frame's measurement to wall_hover (every frame, also with HOVER off). frame: rod_servo's
        board pose (BoardFrame, arm base frame: filtered, on the depth wall) or None; wall: the
        WallTracker's Wall (arm base frame) or None."""
        self.tag_cam = None
        if self.ref is not None and frame is not None:
            self.tag_cam = calib.to_cam_metric(frame.point(self.ref["x"]))
            if self.engage and self.ref["cam"] is None:
                self.ref["cam"] = self.tag_cam
                self.log(f"HOVER: tag #{self.ref['tag_id']} reference {self.ref['cam'][2]:.3f} m ahead")
        if self.engage and self.ref["cam"] is None and now - self.t_engage > 1.0:
            self.stop("the board was not placed on the depth wall within 1 s of the click")
        n_cam = d = None
        if wall is not None:
            n_cam = calib.R.T @ wall.n                 # toward the arm and the camera
            d = float(wall.distance(calib.t))           # the camera's centre, in the base frame, is t
        ready = self.ref is not None and self.ref["cam"] is not None
        msg = dict(t=now, session=self.session or None, engage=self.engage and ready,
                   tag_id=None if self.ref is None else self.ref["tag_id"],
                   ref_cam=self.ref["cam"].tolist() if ready else None,
                   tag_cam=None if self.tag_cam is None else self.tag_cam.tolist(),
                   n_cam=None if n_cam is None else n_cam.tolist(), d=d, ahead=central_depth(depth_m))
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.dest)
        except OSError:
            pass   # wall_hover not running (ICMP port unreachable): fine

    def poll(self, now):
        """wall_hover's answers; ends the session when it gave up on it."""
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
                self.status, self.t_status = json.loads(data), now
            except (BlockingIOError, InterruptedError):
                break
            except (OSError, ValueError):
                continue
        st = self.status
        if not self.engage:
            return
        if st is not None and st.get("session") == self.session:
            if st.get("state") != "off":
                self.seen_active = True
            elif st.get("reason"):   # refused, or a failsafe / the pilot ended it
                self.stop(f"wall_hover: {st['reason']}")
        elif self.t_status is None or now - self.t_status > STATUS_TIMEOUT_S:
            if now - self.t_engage > STATUS_TIMEOUT_S:
                self.stop("no answer from wall_hover (is it running?)")

    def describe(self, now):
        """For the ground station's status."""
        st = self.status if self.t_status is not None and now - self.t_status < STATUS_TIMEOUT_S else None
        out = dict(engage=self.engage, session=self.session or None,
                   tag=None if self.ref is None else self.ref["tag_id"],
                   controller=st is not None)
        if st is not None:
            out.update(state=st.get("state"), px4=st.get("px4"), d=st.get("d"), d_ref=st.get("d_ref"),
                       err_mm=st.get("err_mm"), note=st.get("note") or None)
        if self.ended is not None and now - self.ended[1] < 10.0:
            out["ended"] = self.ended[0]
        return out

    def close(self):
        self.sock.close()
