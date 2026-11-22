"""Hold the drone at the wall from the arm camera: PX4 Offboard position setpoints
from two PID loops on the Jetson.

  depth   forward / back: the camera's perpendicular distance to the wall plane fit
          to the D435 depth (rod_servo's WallTracker), held at --distance-m (0.35 m).
          From wherever it is when HOVER is clicked, the reference moves there
          slowly (--approach-speed).
  tag     left / right and up / down: the board point under the tag nearest the
          image centre when HOVER was clicked (rod_servo picks it), placed every
          frame by the whole board's PnP (all visible tags, so it survives that tag
          being hidden), held where it was in the camera image at the click.

rod_servo does the vision (it owns the D435) and sends one datagram per camera
frame to --port (127.0.0.1:5007): the hover session (HOVER on / off from the
ground station), the reference, and this frame's tag point and wall plane, in the
camera's optical frame (x right, y down, z forward). This process answers with its
status, which rod_servo shows on the ground station.

Control: the errors are split along the wall normal (depth) and two directions in
the wall plane (tag), each through a PID whose output is a displacement (m) of the
camera, clamped to --max-step-m. Rotated into PX4's local NED frame (camera -> body:
the camera looks forward; body -> NED: the vehicle's attitude), it is added to the
vehicle's position at the frame's time: setpoint = position + displacement, sent
at --rate with the yaw held where it was at the click. PX4's position loop flies
it, so the PID gains act on PX4's own (MPC_XY_P / MPC_Z_P) gains.

Engage: HOVER -> stream the current position for --lead-s, request OFFBOARD
(retried), latch the yaw, start the PIDs. Off: HOVER OFF, or a failsafe -> request
--exit-mode (Position) while still streaming the last setpoint, until PX4 is out of
OFFBOARD. A pilot who switches modes or moves the sticks takes over: this process
then stops commanding (it never fights for OFFBOARD).

Failsafes:
  tag not seen                      left / right / up / down held where they are (depth goes on)
  tag not seen > --lost-exit-s       exit to --exit-mode
  no wall plane                     depth held (tag goes on)
  closer than --too-close-m          back off along the wall normal at --backoff-speed
  depth gone while closer than --near-m (the D435 sees nothing closer than ~0.2 m)
                                     back off blind along the last normal, up to
                                     --backoff-max-m; still nothing: exit
  rod_servo silent > --hold-s / --lost-exit-s   hold everything / exit
  no word from PX4 > 1 s             stop sending (PX4's own Offboard-loss failsafe)
The ground station's link going down makes rod_servo end the session (exit).

    conda activate lerobot
    python -m real.wall_hover --mavlink udpin:127.0.0.1:14540     # PX4 SITL (sim/run_sim.sh)
    python -m real.wall_hover --mavlink /dev/ttyXXX --baud 921600  # the drone: a Cube port of its own
    python -m real.wall_hover --self-test                         # offline: simulated vehicle and camera
"""

import argparse
import json
import math
import os
import signal
import socket

# One BLAS thread, as in the Docker image (Dockerfile): numpy's OpenBLAS threads made the wall fit
# slower and hungrier, and outside the container (the desktop, the simulation) they took 20+ cores and
# starved Gazebo / PX4 SITL. Before numpy is imported; the planner process inherits it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

HOVER_PORT = 5007
PX4_POS_P = 0.95   # PX4's position gain (MPC_XY_P / MPC_Z_P defaults): m/s of velocity per m of setpoint offset

# camera optical frame (x right, y down, z forward) -> body FRD, for a camera looking forward
R_BODY_CAM_FORWARD = np.array([[0.0, 0.0, 1.0],
                               [1.0, 0.0, 0.0],
                               [0.0, 1.0, 0.0]])


@dataclass
class HoverParams:
    distance_m: float = 0.35          # camera -> wall plane, held
    approach_speed: float = 0.05      # m/s: the depth reference moves from the click's distance to distance_m
    depth_kp: float = 1.0             # PID on the wall-normal error (m -> m of displacement): 1.0 = as stiff
    #                                   as PX4's own position hold (MPC_XY_P), which it replaces
    depth_ki: float = 0.2             # 1/s
    depth_kd: float = 0.5             # s: damping -- PX4's velocity follows its setpoint ~1 s late (SITL)
    tag_kp: float = 1.0               # PID on the in-plane tag error
    tag_ki: float = 0.2
    tag_kd: float = 0.5
    i_max_m: float = 0.10             # integrator clamp (m of displacement)
    i_zone_m: float = 0.05            # integrate only while the error is this small: not through transients
    max_step_m: float = 0.15          # displacement clamp per axis (PX4 flies at ~MPC_XY_P * this, m/s)
    deadband_m: float = 0.003         # errors smaller than this count as 0 (depth / tag noise)
    d_filter_s: float = 0.1           # derivative low-pass
    hold_s: float = 0.5
    lost_exit_s: float = 3.0
    too_close_m: float = 0.25
    near_m: float = 0.30
    backoff_speed: float = 0.10
    backoff_max_m: float = 0.30
    jump_gate_m: float = 0.05         # a tag point / distance this far from the last one in one frame: an
    jump_frames: float = 5            #   outlier, held through -- unless it stays there this many frames
    max_sp_speed: float = 0.30        # m/s: the setpoint never moves faster (a bad frame can't throw it)
    lead_s: float = 1.0               # setpoints streamed before asking for OFFBOARD
    mode_timeout_s: float = 3.0       # OFFBOARD (or the exit mode) not confirmed in this long: give up


class Pid:
    """PID on one axis: output in metres, integrator and output clamped, derivative of the
    error (low-passed); the integrator only runs while the error is within i_zone and the
    output isn't saturated -- it trims the last centimetre, not the transients."""

    def __init__(self, kp, ki, kd, i_max, out_max, d_filter_s, i_zone=math.inf):
        self.kp, self.ki, self.kd, self.i_max, self.out_max, self.tau = kp, ki, kd, i_max, out_max, d_filter_s
        self.i_zone = i_zone
        self.reset()

    def reset(self):
        self.i, self.prev, self.d = 0.0, None, 0.0

    def update(self, e, dt):
        if self.prev is not None and dt > 0:
            a = dt / (self.tau + dt)
            self.d = (1 - a) * self.d + a * (e - self.prev) / dt
        self.prev = e
        u = self.kp * e + self.i + self.kd * self.d
        if abs(e) < self.i_zone and (abs(u) < self.out_max or np.sign(e) != np.sign(u)):   # anti-windup
            self.i = float(np.clip(self.i + self.ki * e * dt, -self.i_max, self.i_max))
        return float(np.clip(self.kp * e + self.i + self.kd * self.d, -self.out_max, self.out_max))


def rot_ned_body(roll, pitch, yaw):
    """Body FRD -> local NED."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _deadband(e, db):
    return 0.0 if abs(e) < db else e - math.copysign(db, e)


def _vec(v):
    return None if v is None else np.asarray(v, dtype=float)


class HoverController:
    """The hover logic, hardware-free: update() with each camera measurement (or None, to
    run the timeouts) and the vehicle's state; read setpoint / want_mode / status.

    States: off, lead (streaming before OFFBOARD), switching (asked for OFFBOARD), active,
    exiting (asked for the exit mode). want_mode: None, "OFFBOARD" or the exit mode, for
    the MAVLink side to request. setpoint: (ned position, yaw) to stream, or None."""

    def __init__(self, params=None, r_body_cam=R_BODY_CAM_FORWARD, exit_mode="POSCTL", log=print):
        self.p = params or HoverParams()
        self.r_bc = np.asarray(r_body_cam, dtype=float)
        self.exit_mode = exit_mode
        self.log = log
        p = self.p
        self.pid_n = Pid(p.depth_kp, p.depth_ki, p.depth_kd, p.i_max_m, p.max_step_m, p.d_filter_s, p.i_zone_m)
        self.pid_t = [Pid(p.tag_kp, p.tag_ki, p.tag_kd, p.i_max_m, p.max_step_m, p.d_filter_s, p.i_zone_m)
                      for _ in range(2)]
        self.state, self.session, self.reason = "off", None, ""   # reason: why it stopped / refused
        self.note = ""                # what it is doing about missing data now (while active)
        self.setpoint = None          # (ned (3,), yaw)
        self.want_mode = None
        self.t_state = 0.0
        self.yaw = None
        self.d_ref = None
        self.t_tag = self.t_wall = self.t_meas = None   # last time each was seen
        self.n_ned = None             # last wall normal in NED (toward the camera)
        self.backoff = 0.0            # m backed off blind so far
        self.t_ctl = None             # last time the loops ran (a measurement while active)
        self.tag_last = self.d_last = None   # last accepted measurements (outlier gate)
        self.tag_jumps = self.d_jumps = 0
        self.err = None               # (depth, in-plane 1, in-plane 2) errors of the last update, m
        self.d = None
        self.pilot_took_over = False

    # --- helpers

    def _set(self, state, now, reason=""):
        if state != self.state:
            self.log(f"hover: {self.state} -> {state}" + (f" ({reason})" if reason else ""))
        self.state, self.t_state = state, now
        if reason:
            self.reason = reason

    def _exit(self, now, reason):
        """Hand the vehicle back: ask for the exit mode, keep streaming the last setpoint meanwhile."""
        if self.state in ("off", "exiting"):
            return
        if self.state in ("lead", "switching"):   # never had OFFBOARD: just stop
            self._set("off", now, reason)
            self.setpoint, self.want_mode = None, None
            return
        self._set("exiting", now, reason)
        self.want_mode = self.exit_mode

    def status(self):
        e = None if self.err is None else [None if x is None else round(x * 1e3, 1) for x in self.err]
        return dict(state=self.state, session=self.session, reason=self.reason, note=self.note,
                    d=None if self.d is None else round(self.d, 4),
                    d_ref=None if self.d_ref is None else round(self.d_ref, 4),
                    err_mm=e, backoff_m=round(self.backoff, 3))

    # --- main entry

    def update(self, now, meas, veh):
        """meas: rod_servo's datagram (dict) or None; veh: dict(pos (ned), att (roll, pitch, yaw),
        mode (str or None), armed, in_air, pos_at(t) -> ned position at time t) or None (no word)."""
        if meas is not None:
            self.t_meas = now
        engage = meas is not None and meas.get("engage") and meas.get("session") is not None
        session = meas.get("session") if meas is not None else self.session

        # --- off / start
        if self.state == "off":
            if engage and session != self.session and veh is not None:
                self.session, self.reason, self.pilot_took_over = session, "", False
                why = self._can_start(meas, veh)
                if why:
                    self.reason = why
                    self.log(f"hover: refused -- {why}")
                    return
                self._start(now, meas, veh)
            return
        if meas is not None and (not meas.get("engage") or session != self.session):
            self._exit(now, "HOVER off" if not meas.get("engage") else "new session")
        if meas is not None and meas.get("d") is not None:
            self.d = meas["d"]
        if veh is None:
            return

        # --- mode handshake
        if self.state == "lead":
            if now - self.t_state >= self.p.lead_s:
                self._set("switching", now)
                self.want_mode = "OFFBOARD"
        elif self.state == "switching":
            if veh["mode"] == "OFFBOARD":
                self._set("active", now)
                self.want_mode = None
                self._reset_loops(meas, veh)
            elif now - self.t_state > self.p.mode_timeout_s:
                self._set("off", now, f"PX4 did not switch to OFFBOARD (in {veh['mode']})")
                self.setpoint, self.want_mode = None, None
                return
        elif self.state == "exiting":
            if veh["mode"] != "OFFBOARD" or now - self.t_state > self.p.mode_timeout_s:
                if veh["mode"] == "OFFBOARD":
                    self.reason += f" -- PX4 stayed in OFFBOARD, stopping the setpoints ({self.exit_mode} refused)"
                self._set("off", now)
                self.setpoint, self.want_mode = None, None
            return
        elif self.state == "active" and veh["mode"] != "OFFBOARD":
            self.pilot_took_over = True
            self._set("off", now, f"PX4 left OFFBOARD ({veh['mode']}): pilot or failsafe took over")
            self.setpoint, self.want_mode = None, None
            return

        if self.state != "active":
            return

        # --- timeouts
        if self.t_meas is None or now - self.t_meas > self.p.lost_exit_s:
            self._exit(now, f"no measurements from rod_servo for {self.p.lost_exit_s:.0f} s")
            return
        if self.t_tag is not None and now - self.t_tag > self.p.lost_exit_s:
            self._exit(now, f"tag not seen for {self.p.lost_exit_s:.0f} s")
            return
        if meas is None:
            return   # nothing new: the setpoint stays (PX4 holds there)
        # the loops' time step: since the last measurement they ran on (update() also runs between them)
        dt_ctl = 0.0 if self.t_ctl is None else min(max(now - self.t_ctl, 0.0), 0.2)
        self.t_ctl = now
        self._control(now, dt_ctl, meas, veh)

    def _can_start(self, meas, veh):
        if not veh.get("armed") or not veh.get("in_air"):
            return "the drone is not flying"
        if veh["mode"] not in ("POSCTL", "ALTCTL", "OFFBOARD", "HOLD"):
            return f"PX4 is in {veh['mode']}: switch to Position first"
        if meas.get("tag_cam") is None or meas.get("ref_cam") is None:
            return "the board is not visible"
        if meas.get("d") is None:
            return "no wall plane from the depth"
        return None

    def _start(self, now, meas, veh):
        self.yaw = veh["att"][2]
        self.setpoint = (np.asarray(veh["pos"], dtype=float), self.yaw)
        self.t_tag = self.t_wall = now
        self.backoff, self.err, self.d, self.note = 0.0, None, meas.get("d"), ""
        self._set("lead", now, "")
        self.reason = ""
        self.log(f"hover: session {self.session}: holding tag #{meas.get('tag_id')}, "
                 f"{meas.get('d'):.3f} m from the wall -> {self.p.distance_m:.3f} m")

    def _reset_loops(self, meas, veh):
        for pid in [self.pid_n] + self.pid_t:
            pid.reset()
        self.d_ref = self.d if self.d is not None else self.p.distance_m   # the ramp starts where it is
        self.setpoint = (np.asarray(veh["pos"], dtype=float), self.yaw)
        self.t_ctl = None
        self.tag_last = self.d_last = None
        self.tag_jumps = self.d_jumps = 0

    def _control(self, now, dt, meas, veh):
        p = self.p
        t_frame = meas.get("t", now)
        pos = np.asarray(veh["pos_at"](t_frame) if veh.get("pos_at") else veh["pos"], dtype=float)
        r_nb = rot_ned_body(*veh["att"])
        r_nc = r_nb @ self.r_bc

        n_cam, d = _vec(meas.get("n_cam")), meas.get("d")
        tag, ref = _vec(meas.get("tag_cam")), _vec(meas.get("ref_cam"))
        wall_ok = n_cam is not None and d is not None
        tag_ok = tag is not None and ref is not None
        # outliers: a jump in one frame is held through, unless it persists (then it's real)
        if tag_ok and self.tag_last is not None and np.linalg.norm(tag - self.tag_last) > p.jump_gate_m:
            self.tag_jumps += 1
            tag_ok = self.tag_jumps >= p.jump_frames
        if wall_ok and self.d_last is not None and abs(d - self.d_last) > p.jump_gate_m:
            self.d_jumps += 1
            wall_ok = self.d_jumps >= p.jump_frames
        if tag_ok:
            self.tag_last, self.tag_jumps = tag, 0
        if wall_ok:
            self.d_last, self.d_jumps = d, 0
        if wall_ok:
            self.t_wall, self.d = now, d
            n_cam = n_cam / np.linalg.norm(n_cam)
            self.n_ned = r_nc @ n_cam
        if tag_ok:
            self.t_tag = now
        sp_prev = self.setpoint[0]

        # depth reference: slowly from the click's distance to distance_m, its rate fed forward (so the
        # integrator doesn't have to wind up to follow the ramp, and overshoot after it)
        ff = 0.0
        if self.d_ref is not None:
            step = p.approach_speed * dt
            move = float(np.clip(p.distance_m - self.d_ref, -step, step))
            self.d_ref += move
            ff = -move / dt / PX4_POS_P if dt > 0 else 0.0   # + toward the wall

        # in-plane basis (camera frame): t1 ~ camera x (right), t2 ~ camera y (down), both in the wall plane
        n_c = n_cam if wall_ok else (r_nc.T @ self.n_ned if self.n_ned is not None else np.array([0, 0, -1.0]))
        t1 = np.array([1.0, 0, 0]) - n_c[0] * n_c
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n_c, t1)   # n points at the camera (-z), so n x t1 is down (+y)
        if t2[1] < 0:
            t2 = -t2

        # the PIDs' outputs: a displacement of the camera (camera frame)
        disp_c = np.zeros(3)
        notes = []
        e_n = e1 = e2 = None
        if wall_ok:
            if self.backoff > 0.0:   # back from a blind back-off: approach again slowly, from here
                self.d_ref, self.backoff = d, 0.0
                self.pid_n.reset()
            if d < p.too_close_m:
                self.pid_n.reset()
                u_n = -p.backoff_speed / PX4_POS_P     # away from the wall at ~backoff_speed
                notes.append(f"too close ({d:.2f} m): backing off")
            else:
                e_n = _deadband(d - self.d_ref, p.deadband_m)
                u_n = float(np.clip(self.pid_n.update(e_n, dt) + ff, -p.max_step_m, p.max_step_m))
            disp_c -= u_n * n_c        # + error (too far) -> toward the wall (-n)
        elif (self.d is not None and self.d < p.near_m and meas.get("ahead", 0.0) <= 0.0
              and self.n_ned is not None):
            # the depth vanished up close (the D435 sees nothing nearer than ~0.2 m): back off blind
            if self.backoff >= p.backoff_max_m:
                self._exit(now, f"no depth after backing off {p.backoff_max_m:.2f} m")
                return
            stepm = p.backoff_speed * dt
            self.backoff += stepm
            self.pid_n.reset()   # what it integrated before is moot: start over when the depth is back
            self.setpoint = (sp_prev + stepm * self.n_ned, self.yaw)
            self.err = (None, None, None)
            self._note(["depth lost up close: backing off blind"])
            return
        elif now - self.t_wall > p.hold_s:
            notes.append("no wall plane: holding the distance")
        if tag_ok:
            e = tag - ref
            e1, e2 = _deadband(float(e @ t1), p.deadband_m), _deadband(float(e @ t2), p.deadband_m)
            disp_c += self.pid_t[0].update(e1, dt) * t1 + self.pid_t[1].update(e2, dt) * t2
        elif now - self.t_tag > p.hold_s:
            notes.append("tag not seen: holding left / right / up / down")
        self.err = (e_n, e1, e2)

        # the setpoint: from the vehicle's position on the axes being controlled; an axis without
        # its measurement this frame keeps the previous setpoint's (PX4 holds it there)
        n_w = self.n_ned if self.n_ned is not None else r_nb[:, 0]
        P_n = np.outer(n_w, n_w)
        base = pos.copy()
        if not wall_ok:
            base = P_n @ sp_prev + (np.eye(3) - P_n) @ base
        if not tag_ok:
            base = (np.eye(3) - P_n) @ sp_prev + P_n @ base
        sp = base + r_nc @ disp_c
        step = sp - sp_prev   # rate limit: a bad frame can't throw the setpoint
        lim = p.max_sp_speed * max(dt, 0.02)
        if np.linalg.norm(step) > lim:
            sp = sp_prev + step * (lim / np.linalg.norm(step))
        self.setpoint = (sp, self.yaw)
        self._note(notes)

    def _note(self, notes):
        note = "; ".join(notes)
        if note != self.note and note:
            self.log(f"hover: {note}")
        self.note = note


# ------------------------------------------------------------ MAVLink

MODES = {"MANUAL": (1, 0), "ALTCTL": (2, 0), "POSCTL": (3, 0), "OFFBOARD": (6, 0), "HOLD": (4, 3), "LAND": (4, 6)}
MODE_NAMES = {(1, 0): "MANUAL", (2, 0): "ALTCTL", (3, 0): "POSCTL", (3, 1): "POSCTL", (6, 0): "OFFBOARD",
              (4, 2): "TAKEOFF", (4, 3): "HOLD", (4, 4): "MISSION", (4, 5): "RTL", (4, 6): "LAND", (5, 0): "ACRO",
              (7, 0): "STABILIZED"}
POS_YAW_ONLY = 0b100111111000   # SET_POSITION_TARGET_LOCAL_NED type_mask: position + yaw


class Vehicle:
    """PX4 over MAVLink (pymavlink): its mode, arming, position history and attitude on a
    reader thread; mode requests and position setpoints. A companion component of the
    vehicle's own system (default 1/193: 191 is the VIO bridge, 192 the arm's RC trigger)."""

    def __init__(self, url, baud=921600, source_system=1, source_component=193):
        os.environ.setdefault("MAVLINK20", "1")
        from pymavlink import mavutil

        self.mav = mavutil.mavlink
        if url.startswith("/dev/"):
            from real.mavlink_trigger import validate_arm_mavlink_device
            validate_arm_mavlink_device(url)   # never the VIO cable
        self.conn = mavutil.mavlink_connection(url, baud=baud, source_system=source_system,
                                               source_component=source_component, autoreconnect=True)
        self.target = None            # (system, component) of the autopilot
        self.mode = self.armed = None
        self.in_air = False
        self.att = None
        self.hist = deque(maxlen=200)  # (time, ned) LOCAL_POSITION_NED, newest last
        self.t_heard = -math.inf
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        t_hb = -math.inf
        while not self._stop.is_set():
            try:
                now = time.monotonic()
                if now - t_hb >= 1.0:
                    self.conn.mav.heartbeat_send(self.mav.MAV_TYPE_ONBOARD_CONTROLLER,
                                                 self.mav.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                    t_hb = now
                m = self.conn.recv_match(blocking=True, timeout=0.1)
                if m is not None:
                    self._handle(m)
            except Exception as e:   # noqa: BLE001 -- a serial hiccup: keep going, the timeouts catch it
                print(f"mavlink: {e!r}")
                time.sleep(0.5)

    def _handle(self, m):
        t = m.get_type()
        if t == "HEARTBEAT":
            if m.get_srcComponent() != self.mav.MAV_COMP_ID_AUTOPILOT1 or m.type == self.mav.MAV_TYPE_GCS:
                return
            first = self.target is None or time.monotonic() - self.t_heard > 2.0
            self.target = (m.get_srcSystem(), m.get_srcComponent())
            self.t_heard = time.monotonic()
            cm = m.custom_mode
            self.mode = MODE_NAMES.get(((cm >> 16) & 0xFF, (cm >> 24) & 0xFF), f"{(cm >> 16) & 0xFF}/{(cm >> 24) & 0xFF}")
            self.armed = bool(m.base_mode & self.mav.MAV_MODE_FLAG_SAFETY_ARMED)
            if first:
                for msg_id, hz in ((self.mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 50),
                                   (self.mav.MAVLINK_MSG_ID_ATTITUDE, 50),
                                   (self.mav.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 2)):
                    self.conn.mav.command_long_send(*self.target, self.mav.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                                    msg_id, 1e6 / hz, 0, 0, 0, 0, 0)
        elif t == "LOCAL_POSITION_NED":
            with self._lock:
                self.hist.append((time.time(), np.array([m.x, m.y, m.z])))
        elif t == "ATTITUDE":
            self.att = (m.roll, m.pitch, m.yaw)
        elif t == "EXTENDED_SYS_STATE":
            self.in_air = m.landed_state == self.mav.MAV_LANDED_STATE_IN_AIR
        elif t == "STATUSTEXT":
            print(f"PX4: {m.text}")

    def ok(self):
        return self.target is not None and time.monotonic() - self.t_heard < 1.0 and self.hist and self.att

    def pos_at(self, t):
        """Local NED position at time t (time.time()), from the history: the nearest sample."""
        with self._lock:
            if not self.hist:
                return None
            return min(self.hist, key=lambda s: abs(s[0] - t))[1].copy()

    def state(self):
        if not self.ok():
            return None
        with self._lock:
            pos = self.hist[-1][1].copy()
        return dict(pos=pos, att=self.att, mode=self.mode, armed=self.armed, in_air=self.in_air, pos_at=self.pos_at)

    def request_mode(self, name):
        main, sub = MODES[name]
        self.conn.mav.command_long_send(*self.target, self.mav.MAV_CMD_DO_SET_MODE, 0,
                                        self.mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, main, sub, 0, 0, 0, 0)

    def send_setpoint(self, ned, yaw):
        self.conn.mav.set_position_target_local_ned_send(
            int(time.monotonic() * 1e3) & 0xFFFFFFFF, *self.target, self.mav.MAV_FRAME_LOCAL_NED, POS_YAW_ONLY,
            float(ned[0]), float(ned[1]), float(ned[2]), 0, 0, 0, 0, 0, 0, float(yaw), 0)

    def close(self):
        self._stop.set()
        self.conn.close()


class _StillVehicle:
    """--mavlink none (only with --dry-run): no PX4 at all -- a vehicle standing still at the
    origin, level, facing north. The printed offsets are then the camera-derived commands
    alone, in the body frame (forward = where the camera looks)."""

    mode, armed, in_air = "POSCTL", True, True

    def ok(self):
        return True

    def pos_at(self, t):
        return np.zeros(3)

    def state(self):
        return dict(pos=np.zeros(3), att=(0.0, 0.0, 0.0), mode=self.mode, armed=True, in_air=True,
                    pos_at=self.pos_at)

    def close(self):
        pass


# ------------------------------------------------------------ main


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def run(args):
    # docker stop (SIGTERM) and a closed terminal (SIGHUP) as Ctrl-C: hand the drone back first
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGHUP, _interrupt)
    params = HoverParams(**{k: getattr(args, k) for k in asdict(HoverParams()) if hasattr(args, k)})
    ctl = HoverController(params, exit_mode=args.exit_mode)
    dry = args.dry_run
    if args.mavlink.lower() == "none":
        if not dry:
            raise SystemExit("--mavlink none needs --dry-run")
        veh = _StillVehicle()
    else:
        veh = Vehicle(args.mavlink, args.baud, source_component=args.compid)
    # --dry-run: nothing is ever sent to PX4 (no setpoints, no mode requests; only the reader's heartbeat
    # and message-rate requests). The controller is told what it would see if PX4 obeyed: armed, flying,
    # Position before the click, OFFBOARD once it asks for it, the exit mode when it hands back.
    fake = dict(mode=None)

    def vstate():
        vs = veh.state()
        if vs is None or not dry:
            return vs
        return dict(vs, armed=True, in_air=True, mode=fake["mode"] or "POSCTL")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", args.port))
    sock.settimeout(0.05)
    log = None
    if args.log:
        os.makedirs(args.log, exist_ok=True)
        log = open(os.path.join(args.log, time.strftime("hover-%Y%m%d-%H%M%S.jsonl")), "a", buffering=1)
        print(f"log: {log.name}")
    stop = threading.Event()
    lock = threading.Lock()

    def stream():
        """Setpoints at --rate, whatever the camera does; mode requests every 0.5 s while wanted."""
        t_mode = -math.inf
        while not stop.is_set():
            with lock:
                sp, want, mode = ctl.setpoint, ctl.want_mode, veh.mode
            if sp is not None and veh.ok() and not dry:
                veh.send_setpoint(*sp)
                if want is not None and want != mode and time.monotonic() - t_mode > 0.5:
                    veh.request_mode(want)
                    t_mode = time.monotonic()
            time.sleep(1.0 / args.rate)

    threading.Thread(target=stream, daemon=True).start()
    print(f"wall_hover: PX4 on {args.mavlink}, measurements on 127.0.0.1:{args.port}; "
          f"hold {params.distance_m:.2f} m from the wall")
    if dry:
        print("DRY RUN: nothing is sent to PX4 (no OFFBOARD, no setpoints); the commands are printed.\n"
              "  The drone doesn't follow them, so the errors don't shrink: the P term shows the direction,\n"
              f"  the I term keeps growing up to --i-max-m, each axis clamps at --max-step-m ({params.max_step_m} m).\n"
              "  cmd = setpoint - current position: F/R/D in the body frame (forward = the camera's view).")
    peer, t_status, t_print = None, 0.0, 0.0
    dry_period = 1.0 / max(args.print_hz, 0.1)
    try:
        while True:
            meas = None
            try:
                data, peer = sock.recvfrom(65536)
                meas = json.loads(data)
            except socket.timeout:
                pass
            except (OSError, ValueError) as e:
                print(f"bad datagram: {e!r}")
            now = time.time()
            with lock:
                vs = vstate()
                ctl.update(now, meas, vs)
                if dry:   # PX4 "obeys" at once
                    if ctl.want_mode is not None and ctl.want_mode != fake["mode"]:
                        print(f"DRY RUN: would ask PX4 for {ctl.want_mode} (not sent)", flush=True)
                        fake["mode"] = ctl.want_mode
                    if ctl.state == "off":
                        fake["mode"] = None
                st = ctl.status()
            st.update(px4=veh.mode if veh.ok() else None, armed=veh.armed)
            cmd_b = cmd_n = None
            if dry and ctl.setpoint is not None and vs is not None:
                cmd_n = ctl.setpoint[0] - np.asarray(vs["pos"], dtype=float)
                cmd_b = rot_ned_body(*vs["att"]).T @ cmd_n
                st["px4"] = f"{st['px4']} DRY"
                st["note"] = (f"DRY cmd F {cmd_b[0] * 1e3:+.0f} R {cmd_b[1] * 1e3:+.0f} D {cmd_b[2] * 1e3:+.0f} mm"
                              + (f"; {st['note']}" if st["note"] else ""))
            if peer is not None and (meas is not None or now - t_status > 0.2):
                try:
                    sock.sendto(json.dumps(st).encode(), peer)
                except OSError:
                    pass
                t_status = now
            if log is not None and meas is not None:
                sp = ctl.setpoint
                vs = veh.state()
                log.write(json.dumps(dict(t=round(now, 3), **st, meas_t=meas.get("t"), dry=dry,
                                          sp=None if sp is None else [round(float(x), 4) for x in sp[0]],
                                          pos=None if vs is None else [round(float(x), 4) for x in vs["pos"]],
                                          cmd_frd=None if cmd_b is None else [round(float(x), 4) for x in cmd_b]))
                          + "\n")
            if dry and now - t_print > dry_period and ctl.state != "off":
                t_print = now
                e = st["err_mm"] or [None] * 3
                fmt = lambda x: "  --" if x is None else f"{x:+6.1f}"   # noqa: E731
                fmt_m = lambda x: "  -- " if x is None else f"{x:.3f}"   # noqa: E731
                line = (f"[DRY {ctl.state:9s} PX4 {veh.mode if veh.ok() else None}] "
                        f"d {fmt_m(st['d'])} -> {fmt_m(st['d_ref'])} m | "
                        f"err mm depth {fmt(e[0])} x {fmt(e[1])} y {fmt(e[2])}")
                if cmd_b is not None:
                    line += (f" | cmd mm F {cmd_b[0] * 1e3:+6.1f} R {cmd_b[1] * 1e3:+6.1f} D {cmd_b[2] * 1e3:+6.1f}"
                             f" (NED {cmd_n[0] * 1e3:+.0f} {cmd_n[1] * 1e3:+.0f} {cmd_n[2] * 1e3:+.0f}"
                             f", yaw {math.degrees(ctl.setpoint[1]):.1f} deg)")
                print(line + (f"  [{ctl.note}]" if ctl.note else ""), flush=True)
            elif not dry and now - t_print > 1.0 and ctl.state != "off":
                t_print = now
                e = st["err_mm"] or [None] * 3
                fmt = lambda x: "  --" if x is None else f"{x:+5.1f}"   # noqa: E731
                print(f"hover {ctl.state:9s} PX4 {st['px4']}: d {st['d'] or 0:.3f} -> {st['d_ref'] or 0:.3f} m, "
                      f"err mm depth {fmt(e[0])} x {fmt(e[1])} y {fmt(e[2])}"
                      + (f"  [{ctl.note}]" if ctl.note else ""), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        with lock:
            if ctl.state in ("active", "switching", "lead"):
                ctl._exit(time.time(), "wall_hover stopped")
        t_end = time.time() + 3.0
        while ctl.state == "exiting" and time.time() < t_end:
            with lock:
                if dry and ctl.want_mode is not None:
                    fake["mode"] = ctl.want_mode
                ctl.update(time.time(), None, vstate())
            time.sleep(0.05)
        stop.set()
        veh.close()
        if log is not None:
            log.close()


# ------------------------------------------------------------ self-test


class _SimVehicle:
    """PX4 in Offboard, roughly: velocity = MPC_XY_P * (setpoint - estimate), limited in speed
    and acceleration, plus a wind gust; the estimate drifts from the truth (VIO), which the
    camera sees and the position setpoints don't."""

    def __init__(self, pos, yaw, rng):
        self.true = np.array(pos, float)
        self.v = np.zeros(3)
        self.drift = np.zeros(3)
        self.yaw = yaw
        self.mode = "POSCTL"
        self.rng = rng
        self.hist = deque(maxlen=200)

    def step(self, t, dt, sp, gust, push, drift_v):
        """gust: wind (m/s^2) that PX4's velocity loop works against; push: a velocity the vehicle
        is shoved at that it can't resist (a strong gust, for the failsafes); drift_v: the
        estimate drifting away from the truth (m/s, VIO), on top of a random walk."""
        if self.mode == "OFFBOARD" and sp is not None:
            v_sp = 0.95 * (sp[0] - (self.true + self.drift))
            v_sp = v_sp * min(1.0, 1.0 / max(np.linalg.norm(v_sp), 1e-9))
            self.v += np.clip(v_sp - self.v, -3 * dt, 3 * dt)
        else:
            self.v *= 0.9   # Position mode: holds (roughly)
        self.v += gust * dt
        self.true += (self.v + push) * dt
        self.drift += drift_v * dt + self.rng.normal(0, 0.004, 3) * math.sqrt(dt)
        self.hist.append((t, self.true + self.drift))

    def state(self):
        def pos_at(t):
            return min(self.hist, key=lambda s: abs(s[0] - t))[1].copy()
        return dict(pos=self.true + self.drift, att=(0.0, 0.0, self.yaw), mode=self.mode, armed=True, in_air=True,
                    pos_at=pos_at)


def _self_test():
    """A vehicle facing a wall (normal along NED -x of the camera's view), a tag point on it,
    the camera 0.55 m out: HOVER brings it to 0.35 m and onto the reference, through gusts and
    an estimate that drifts; then the failsafes: tag hidden (hold, then exit), too close (back
    off), depth gone up close (blind back-off), HOVER off, the pilot taking over."""
    rng = np.random.default_rng(0)
    yaw = math.radians(90.0)                      # facing east
    wall_e = 2.9                                   # wall plane: east = 2.9 (NED y)
    tag_w = np.array([0.0, wall_e, -1.4])          # the reference tag point (NED)
    r_nc = rot_ned_body(0, 0, yaw) @ R_BODY_CAM_FORWARD
    cam_off = np.array([0.0, 0.713, 0.10])         # camera from the body centre (NED, facing east)

    def run_case(name, script, t_end=40.0, expect=None):
        logs = []
        ctl = HoverController(HoverParams(), log=logs.append)
        cam0 = np.array([0.03, wall_e - 0.55, -1.38])   # camera 0.55 m out, 3 cm right, 2 cm high
        veh = _SimVehicle(cam0 - cam_off, yaw, rng)
        ref_cam = None
        out = dict(errs=[], states=[], logs=logs, ctl=ctl, veh=veh)
        lat = deque()
        t, dt = 0.0, 1 / 50
        k = 0
        while t < t_end:
            t += dt
            k += 1
            cam = veh.true + cam_off
            ev = script(t, veh)
            gust = ev.get("gust", np.zeros(3))
            meas = None
            if k % 2 == 0:   # camera at 25 Hz, 60 ms late
                p_tag = r_nc.T @ (tag_w - cam) + rng.normal(0, 0.001, 3)
                d = wall_e - cam[1] + rng.normal(0, 0.001)
                if ref_cam is None:
                    ref_cam = r_nc.T @ (tag_w - (np.array([0.0, wall_e - 0.55, -1.40])))   # click pose: on the tag
                m = dict(t=t, engage=ev.get("engage", True), session=ev.get("session", 1), tag_id=19,
                         ref_cam=ref_cam.tolist(), tag_cam=None if ev.get("hide_tag") else p_tag.tolist(),
                         n_cam=None if ev.get("no_depth") or d < 0.2 else (r_nc.T @ np.array([0, -1.0, 0])).tolist(),
                         d=None if ev.get("no_depth") or d < 0.2 else d,
                         ahead=0.0 if ev.get("no_depth") or d < 0.2 else d)
                lat.append((t + 0.06, m))
            while lat and lat[0][0] <= t:
                meas = lat.popleft()[1]
            if ev.get("pilot"):
                veh.mode = "POSCTL"
            ctl.update(t, meas, veh.state())
            if ctl.want_mode == "OFFBOARD" and veh.mode != "OFFBOARD" and not ev.get("pilot"):
                veh.mode = "OFFBOARD"
            elif ctl.want_mode == "POSCTL":
                veh.mode = "POSCTL"
            veh.step(t, dt, ctl.setpoint if veh.mode == "OFFBOARD" else None, gust, ev.get("push", np.zeros(3)),
                     ev.get("drift", np.zeros(3)))
            cam = veh.true + cam_off
            out["errs"].append((t, wall_e - cam[1], cam[0] - tag_w[0], cam[2] - (-1.40)))
            out["states"].append(ctl.state)
        return out

    checks = []
    # 1: converge and hold through gusts and estimate drift
    def gusty(t, veh):   # wind from 15 s; the estimate drifts 5 mm/s east (toward the wall) 20-30 s
        g = np.array([0.3 * math.sin(0.7 * t), 0.3 * math.sin(0.5 * t + 1), 0.1 * math.sin(0.9 * t)]) if t > 15 \
            else np.zeros(3)
        return dict(gust=g, drift=np.array([0.0, 0.005, 0.0]) if 20 < t < 30 else np.zeros(3))
    o = run_case("hold", gusty, 45.0)
    e = np.array([x for x in o["errs"] if x[0] > 15])   # approach done by ~8 s; wind from 15 s
    d_mean = float(np.mean(e[:, 1] - 0.35))
    d_rms = float(np.sqrt(np.mean((e[:, 1] - 0.35) ** 2)))
    lat_rms = float(np.sqrt(np.mean(e[:, 2] ** 2 + e[:, 3] ** 2)))
    d0 = [x for x in o["errs"] if x[0] > 3]
    approach_ok = max(abs(np.diff([x[1] for x in d0]))) * 50 < 0.12   # never faster than ~0.1 m/s toward the wall
    # the floor is the estimate's own noise (random walk 4 mm/s^0.5): PX4 holds the estimate, the camera
    # corrects what that moves the vehicle, at ~0.8 rad/s
    checks += [("holds: depth mean < 2 mm, rms < 7 mm; tag rms < 7 mm (wind + VIO drift)",
                abs(d_mean) < 0.002 and d_rms < 0.007 and lat_rms < 0.007),
               ("approach is slow", approach_ok), ("stays active", o["ctl"].state == "active")]
    print(f"  hold: depth mean {d_mean * 1e3:+.1f} mm, rms {d_rms * 1e3:.1f} mm; tag rms {lat_rms * 1e3:.1f} mm "
          f"(15-45 s: wind, 5 mm/s VIO drift 20-30 s)")

    # 2: tag hidden for 2 s (hold), then for 4 s (exit)
    o = run_case("hide", lambda t, v: dict(hide_tag=20 < t < 22 or t > 30), 40.0)
    s = o["states"]
    checks += [("tag hidden 2 s: still active", s[int(23 * 50)] == "active"),
               ("tag hidden > 3 s: exits to Position", o["ctl"].state == "off" and "tag not seen" in o["ctl"].reason)]

    # 3: pushed too close (gust into the wall), backs off
    o = run_case("close", lambda t, v: dict(push=np.array([0, 0.25, 0]) if 20 < t < 21.2 else np.zeros(3)), 35.0)
    dmin = min(x[1] for x in o["errs"] if x[0] > 19)
    checks += [("too close: backed off and recovered", any("backing off" in l for l in o["logs"])
                and abs(o["errs"][-1][1] - 0.35) < 0.01 and o["ctl"].state == "active")]
    print(f"  too close: closest {dmin * 1e3:.0f} mm, end {o['errs'][-1][1] * 1e3:.0f} mm")

    # 4: depth gone up close: blind back-off, then the depth returns
    # shoved to ~0.27 m, then the depth drops out for 2 s (as if under the D435's minimum range)
    o = run_case("blind", lambda t, v: dict(no_depth=19.4 < t < 21.4, push=np.array([0, 0.2, 0]) if 18.8 < t < 19.4
                                                     else np.zeros(3)), 35.0)
    d_lost = [x[1] for x in o["errs"] if 19.4 < x[0] < 19.5]
    checks += [("depth lost up close: backed off blind and recovered",
                any("depth lost up close" in l for l in o["logs"]) and o["ctl"].state == "active"
                and abs(o["errs"][-1][1] - 0.35) < 0.01)]
    print(f"  depth lost at {np.mean(d_lost) * 1e3:.0f} mm, end {o['errs'][-1][1] * 1e3:.0f} mm")

    # 5: HOVER off -> exits to Position; 6: pilot takes over -> stops
    o = run_case("off", lambda t, v: dict(engage=t < 20), 25.0)
    checks += [("HOVER off: back to Position", o["ctl"].state == "off" and o["veh"].mode == "POSCTL")]
    o = run_case("pilot", lambda t, v: dict(pilot=t > 20), 25.0)
    checks += [("pilot takes over: stops", o["ctl"].state == "off" and o["ctl"].pilot_took_over)]

    for name, ok in checks:
        print(f"  {'ok ' if ok else 'BAD'} {name}")
    ok = all(c[1] for c in checks)
    print("wall_hover self-test:", "ok" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mavlink", default=os.environ.get("HOVER_MAVLINK_URL", "udpin:127.0.0.1:14540"),
                    help="PX4: udpin:127.0.0.1:14540 (SITL's offboard port), or the Cube port given to the "
                         "arm (never the VIO FTDI cable)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--compid", type=int, default=193, help="MAVLink component id (191 VIO, 192 the arm's trigger)")
    ap.add_argument("--port", type=int, default=HOVER_PORT, help="rod_servo's measurements (localhost UDP)")
    ap.add_argument("--rate", type=float, default=50.0, help="setpoints per second")
    ap.add_argument("--exit-mode", default="POSCTL", choices=("POSCTL", "HOLD"), help="mode to hand back in")
    ap.add_argument("--log", metavar="DIR", default=None, help="JSON line per measurement: errors, setpoint")
    g = ap.add_argument_group("control (HoverParams; lengths in m, speeds in m/s, times in s)")
    for name, val in asdict(HoverParams()).items():
        g.add_argument("--" + name.replace("_", "-"), dest=name, type=float, default=val)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="send PX4 nothing (no OFFBOARD, no setpoints): print the commands it would send. "
                         "PX4 is only read (position, attitude); --mavlink none: no PX4 at all")
    ap.add_argument("--print-hz", type=float, default=5.0, help="--dry-run: command lines per second")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(0 if _self_test() else 1)
    run(args)


if __name__ == "__main__":
    main()
