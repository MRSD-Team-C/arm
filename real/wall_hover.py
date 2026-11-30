"""Hold the drone at the wall from the arm camera: PX4 Offboard position setpoints
from two PID loops on the Jetson.

  depth   forward / back: the camera's perpendicular distance to the wall plane fit
          to the D435 depth (rod_servo's WallTracker), held at --distance-m (0.5 m).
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

Measurements: every field must be finite and plausible (clean_measurement), else it counts as
missing; the tag point must lie on the depth wall (--plane-tol-m) and its error be believable
(--max-err-m); a jump bigger than --jump-gate-m in one frame is held through unless it persists
--jump-frames frames. An axis whose measurement is missing is held where the vehicle was when it
went missing (not at the last setpoint, which carries the last command).

Failsafes:
  tag not seen                      left / right / up / down held where the vehicle is (depth goes on)
  tag not seen > --lost-exit-s       exit to --exit-mode
  no wall plane                     depth held where the vehicle is (tag goes on)
  closer than --too-close-m          back off along the wall normal at --backoff-speed
  depth gone while closer than --near-m (the D435 sees nothing closer than ~0.2 m)
                                     back off blind along the last normal, up to
                                     --backoff-max-m; still nothing: exit
  rod_servo silent > --meas-gap-s / --lost-exit-s   hold where the vehicle is / exit
  PX4's state not current           stop sending (PX4's own Offboard-loss failsafe); after
    (heartbeat > 3 s, position or      --px4-lost-s give up
    attitude > 0.5 s old)
  main loop stalled > --watchdog-s   stop sending (PX4's own Offboard-loss failsafe)
The ground station's link going down makes rod_servo end the session (exit).

    conda activate lerobot
    python -m real.wall_hover --mavlink udpin:127.0.0.1:14540     # PX4 SITL (sim/run_sim.sh)
    python -m real.wall_hover --mavlink /dev/ttyXXX --baud 921600  # the drone: a Cube port of its own
    python -m real.wall_hover --self-test                         # offline: simulated vehicle and camera

Watching it: --log DIR writes a JSON line per measurement (log_record; real.plot_hover plots one), and
real.hover_viz on the ground station subscribes to --viz-port (5008, over Herelink's IP link) and draws
the offset (PX4's and the camera's) and the correction live -- with --dry-run, the control shown in
flight without PX4 flying it.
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
VIZ_PORT = 5008     # real.hover_viz (the ground station) subscribes here
VIZ_SUB_S = 3.0     # it re-subscribes every second; silent this long: stop streaming to it
PX4_POS_P = 0.95   # PX4's position gain (MPC_XY_P / MPC_Z_P defaults): m/s of velocity per m of setpoint offset

# camera optical frame (x right, y down, z forward) -> body FRD, for a camera looking forward
R_BODY_CAM_FORWARD = np.array([[0.0, 0.0, 1.0],
                               [1.0, 0.0, 0.0],
                               [0.0, 1.0, 0.0]])


@dataclass
class HoverParams:
    distance_m: float = 0.50          # camera -> wall plane, held
    approach_speed: float = 0.03      # m/s: the depth reference moves from the click's distance to distance_m
    depth_kp: float = 1.0             # PID on the wall-normal error (m -> m of displacement): 1.0 = as stiff
    #                                   as PX4's own position hold (MPC_XY_P), which it replaces
    depth_ki: float = 0.2             # 1/s
    depth_kd: float = 0.5             # s: damping -- PX4's velocity follows its setpoint ~1 s late (SITL)
    tag_kp: float = 1.0               # PID on the in-plane tag error
    tag_ki: float = 0.2
    tag_kd: float = 0.5
    i_max_m: float = 0.05             # integrator clamp (m of displacement)
    i_zone_m: float = 0.05            # integrate only while the error is this small: not through transients
    max_step_m: float = 0.08          # displacement clamp per axis (PX4 flies at ~MPC_XY_P * this, m/s)
    deadband_m: float = 0.003         # errors smaller than this count as 0 (depth / tag noise)
    d_filter_s: float = 0.1           # derivative low-pass
    hold_s: float = 0.5
    lost_exit_s: float = 3.0
    too_close_m: float = 0.25
    near_m: float = 0.30
    backoff_speed: float = 0.08
    backoff_max_m: float = 0.30
    jump_gate_m: float = 0.05         # a tag point / distance this far from the last one in one frame: an
    jump_frames: float = 10           #   outlier, held through -- unless it stays there this many frames
    max_sp_speed: float = 0.15        # m/s: the setpoint never moves faster (a bad frame can't throw it)
    lead_s: float = 1.0               # setpoints streamed before asking for OFFBOARD
    mode_timeout_s: float = 3.0       # OFFBOARD (or the exit mode) not confirmed in this long: give up
    meas_gap_s: float = 0.25          # rod_servo silent this long: hold the vehicle where it is now
    max_err_m: float = 0.30           # a tag error bigger than this is not believed: held instead
    plane_tol_m: float = 0.05         # tag point this far off the depth wall: the frame is inconsistent, held
    px4_lost_s: float = 2.0           # no usable PX4 state this long while engaged: give up (PX4's failsafe)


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
        self.terms = None

    def update(self, e, dt):
        if self.prev is not None and dt > 0:
            a = dt / (self.tau + dt)
            self.d = (1 - a) * self.d + a * (e - self.prev) / dt
        self.prev = e
        u = self.kp * e + self.i + self.kd * self.d
        if abs(e) < self.i_zone and (abs(u) < self.out_max or np.sign(e) != np.sign(u)):   # anti-windup
            self.i = float(np.clip(self.i + self.ki * e * dt, -self.i_max, self.i_max))
        self.terms = (self.kp * e, self.i, self.kd * self.d)   # for the log
        return float(np.clip(self.kp * e + self.i + self.kd * self.d, -self.out_max, self.out_max))


def rot_ned_body(roll, pitch, yaw):
    """Body FRD -> local NED."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _deadband(e, db):
    return 0.0 if abs(e) < db else e - math.copysign(db, e)


def _finite(x):
    """x as a finite float, or None (NaN, inf, not a number)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _finite_vec(v):
    """v as a finite 3-vector, or None."""
    try:
        a = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None
    return a if a.shape == (3,) and bool(np.all(np.isfinite(a))) else None


def clean_measurement(meas):
    """rod_servo's datagram with every field that isn't a finite, plausible value set to None
    (so it counts as missing, and the axis it drives is held): returns (clean copy, rejected
    field names). Points are in the camera frame (z forward), so they must be ahead of it;
    the wall normal must point back at the camera; distances 5 cm .. 5 m."""
    m = dict(meas)
    bad = []
    for k in ("tag_cam", "ref_cam"):
        if m.get(k) is not None:
            v = _finite_vec(m[k])
            if v is None or not 0.05 < v[2] < 5.0:
                bad.append(k)
                v = None
            m[k] = v
    if m.get("n_cam") is not None:
        v = _finite_vec(m["n_cam"])
        nn = float(np.linalg.norm(v)) if v is not None else 0.0
        if v is None or not 0.5 < nn < 2.0 or v[2] / nn > -0.3:   # toward the camera: -z, within ~72 deg
            bad.append("n_cam")
            m["n_cam"] = None
        else:
            m["n_cam"] = v / nn
    if m.get("d") is not None:
        d = _finite(m["d"])
        if d is None or not 0.05 < d < 5.0:
            bad.append("d")
            d = None
        m["d"] = d
    ahead = _finite(m.get("ahead", 0.0))
    m["ahead"] = ahead if ahead is not None and ahead >= 0.0 else 0.0
    if m.get("t") is not None and _finite(m["t"]) is None:
        bad.append("t")
        m["t"] = None
    return m, bad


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
        # "hold here": where an axis is held since its measurement went missing (the vehicle's position
        # at that moment, not the last setpoint -- which may be up to max_step_m further on)
        self.anchor_n = self.anchor_t = None
        self.held_all = False         # rod_servo silent: the whole setpoint re-anchored at the vehicle
        self.t_veh = None             # last time PX4's state was usable
        self.n_bad = 0                # measurements with rejected (non-finite / implausible) fields
        self.dbg = None               # this measurement's control internals, for the log (_control)
        self.hold = None              # PX4's position and d_ref when the loops started (_reset_loops)
        self.pos_click = None         # PX4's position at the click (_start), when the tag reference was taken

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
            self.dbg = None
            meas, bad = clean_measurement(meas)
            if bad:
                self.n_bad += 1
                if self.n_bad == 1 or self.n_bad % 100 == 0:
                    self.log(f"hover: rejected non-finite / implausible {', '.join(bad)} ({self.n_bad} so far)")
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
            # no usable PX4 state (link down, or position / attitude stale): nothing is streamed meanwhile
            # (Vehicle.ok), so PX4's own Offboard-loss failsafe takes the vehicle; give up after a while
            if self.t_veh is not None and now - self.t_veh > self.p.px4_lost_s:
                self._set("off", now, f"no usable state from PX4 for {self.p.px4_lost_s:.0f} s "
                                      "(PX4's Offboard-loss failsafe flies)")
                self.setpoint, self.want_mode = None, None
            return
        self.t_veh = now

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
            # rod_servo silent: past meas_gap_s, hold the vehicle where it is now -- not at the last
            # setpoint, which carries the last command (up to max_step_m on, maybe toward the wall)
            if now - self.t_meas > self.p.meas_gap_s and not self.held_all:
                self._hold_here(veh)
                self._note(["no measurements: holding position"])
            return
        if self.held_all:   # measurements back: start the loops over from here
            self.held_all = False
            for pid in [self.pid_n] + self.pid_t:
                pid.reset()
            self.t_ctl = None
        # the loops' time step: since the last measurement they ran on (update() also runs between them)
        dt_ctl = 0.0 if self.t_ctl is None else min(max(now - self.t_ctl, 0.0), 0.2)
        self.t_ctl = now
        self._control(now, dt_ctl, meas, veh)

    def _hold_here(self, veh):
        """Re-anchor the whole setpoint at the vehicle's current position (PX4 stops there)."""
        pos = np.asarray(veh["pos"], dtype=float)
        self.setpoint = (pos.copy(), self.yaw)
        self.anchor_n = self.anchor_t = pos.copy()
        self.held_all = True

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
        self.pos_click = np.asarray(veh["pos"], dtype=float).tolist()   # the tag reference is taken now
        self.setpoint = (np.asarray(veh["pos"], dtype=float), self.yaw)
        self.t_tag = self.t_wall = now
        self.backoff, self.err, self.d, self.note = 0.0, None, meas.get("d"), ""
        self.anchor_n = self.anchor_t = None
        self.held_all = False
        self.hold = None
        self.t_veh = now
        self._set("lead", now, "")
        self.reason = ""
        self.log(f"hover: session {self.session}: holding tag #{meas.get('tag_id')}, "
                 f"{meas.get('d'):.3f} m from the wall -> {self.p.distance_m:.3f} m")

    def _reset_loops(self, meas, veh):
        for pid in [self.pid_n] + self.pid_t:
            pid.reset()
        self.d_ref = self.d if self.d is not None else self.p.distance_m   # the ramp starts where it is
        self.setpoint = (np.asarray(veh["pos"], dtype=float), self.yaw)
        # for the log / hover_viz: where the vehicle was when the loops started (PX4's word), and the depth
        # reference then -- the hold point in NED is there, moved along the wall normal as d_ref ramps
        self.hold = dict(pos=np.asarray(veh["pos"], dtype=float).tolist(), d0=self.d_ref, pos_click=self.pos_click)
        self.t_ctl = None
        self.tag_last = self.d_last = None
        self.tag_jumps = self.d_jumps = 0
        self.anchor_n = self.anchor_t = None
        self.held_all = False

    def _control(self, now, dt, meas, veh):
        p = self.p
        t_frame = meas.get("t") if meas.get("t") is not None else now
        pos = np.asarray(veh["pos_at"](t_frame) if veh.get("pos_at") else veh["pos"], dtype=float)
        r_nb = rot_ned_body(*veh["att"])
        r_nc = r_nb @ self.r_bc

        # (clean_measurement has made every field finite and plausible, or None)
        n_cam, d = meas.get("n_cam"), meas.get("d")
        tag, ref = meas.get("tag_cam"), meas.get("ref_cam")
        wall_ok = n_cam is not None and d is not None
        tag_ok = tag is not None and ref is not None
        notes = []
        # consistency: the tag point lies on the wall the depth sees (rod_servo lays the board onto it); off
        # it, one of the two is wrong and neither is believed this frame
        if wall_ok and tag_ok:
            off = abs(float(n_cam @ tag) + d)   # n toward the camera: n . x = -d on the wall
            if off > p.plane_tol_m:
                wall_ok = tag_ok = False
                notes.append(f"tag {off * 1e3:.0f} mm off the depth wall: holding")
        if tag_ok and np.linalg.norm(tag - ref) > p.max_err_m:
            tag_ok = False
            notes.append(f"tag error {np.linalg.norm(tag - ref) * 1e3:.0f} mm: not believed, holding")
        # outliers: a jump in one frame is held through, unless it persists (then it's real, and that
        # axis' loop starts over from it: no derivative kick from the jump)
        if tag_ok and self.tag_last is not None and np.linalg.norm(tag - self.tag_last) > p.jump_gate_m:
            self.tag_jumps += 1
            tag_ok = self.tag_jumps >= p.jump_frames
            if tag_ok:
                for pid in self.pid_t:
                    pid.reset()
        if wall_ok and self.d_last is not None and abs(d - self.d_last) > p.jump_gate_m:
            self.d_jumps += 1
            wall_ok = self.d_jumps >= p.jump_frames
            if wall_ok:
                self.pid_n.reset()
        if tag_ok:
            self.tag_last, self.tag_jumps = tag, 0
        if wall_ok:
            self.d_last, self.d_jumps = d, 0
        if wall_ok:
            self.t_wall, self.d = now, d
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
            self.anchor_n = None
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
        # for the log: where the camera says the vehicle is off the hold point (distance_m off the wall,
        # the tag where it was at the click), raw (no deadband, the final distance, not the ramp), along
        # the wall frame in NED: fwd (into the wall, -n), right (t1), down (t2)
        terms = lambda pid: None if pid.terms is None else [round(x, 5) for x in pid.terms]   # noqa: E731
        self.dbg = dict(pos_f=pos.tolist(), att=[float(a) for a in veh["att"]],
                        fwd=(-(r_nc @ n_c)).tolist(), right=(r_nc @ t1).tolist(), down=(r_nc @ t2).tolist(),
                        off=[None if not wall_ok else p.distance_m - d,
                             None if not tag_ok else -float((tag - ref) @ t1),
                             None if not tag_ok else -float((tag - ref) @ t2)],
                        off_ref=[None if not wall_ok else self.d_ref - d,   # the same, from the depth
                                 None if not tag_ok else -float((tag - ref) @ t1),   # reference now (ramp)
                                 None if not tag_ok else -float((tag - ref) @ t2)],
                        hold=self.hold,
                        d_ref=self.d_ref, pid=[terms(self.pid_n) if e_n is not None else None,
                                                  terms(self.pid_t[0]) if e1 is not None else None,
                                                  terms(self.pid_t[1]) if e2 is not None else None],
                        disp=(r_nc @ disp_c).tolist())

        # the setpoint: from the vehicle's position on the axes being controlled; an axis without its
        # measurement this frame is held where the vehicle was when it went missing ("hold here")
        n_w = self.n_ned if self.n_ned is not None else r_nb[:, 0]
        P_n = np.outer(n_w, n_w)
        P_t = np.eye(3) - P_n
        if wall_ok:
            self.anchor_n = None
        elif self.anchor_n is None:
            self.anchor_n = pos.copy()
        if tag_ok:
            self.anchor_t = None
        elif self.anchor_t is None:
            self.anchor_t = pos.copy()
        base = pos.copy()
        if not wall_ok:
            base = P_n @ self.anchor_n + P_t @ base
        if not tag_ok:
            base = P_t @ self.anchor_t + P_n @ base
        sp_cmd = base + r_nc @ disp_c
        # rate limit what the measurements drive (a bad frame can't throw the setpoint); a held axis goes
        # straight to its anchor (the vehicle's own position: no motion is commanded)
        ctrl = (P_n if wall_ok else 0.0) + (P_t if tag_ok else 0.0)
        step = sp_cmd - sp_prev
        step_c = ctrl @ step if wall_ok or tag_ok else np.zeros(3)
        lim = p.max_sp_speed * max(dt, 0.02)
        if np.linalg.norm(step_c) > lim:
            step_c = step_c * (lim / np.linalg.norm(step_c))
        sp = sp_prev + step_c + (step - (ctrl @ step if wall_ok or tag_ok else np.zeros(3)))
        if not np.all(np.isfinite(sp)):   # never streamed (clean_measurement should make this impossible)
            sp = pos.copy()
            notes.append("non-finite setpoint: holding position")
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
        # last arrival (time.monotonic) of: a HEARTBEAT, any message, the position, the attitude -- all from
        # the autopilot. ok() needs all of them fresh: a link that still carries heartbeats but no position
        # (or an old one) must not be flown on
        self.t_heard = self.t_rx = self.t_pos = self.t_att = -math.inf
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
        if t == "BAD_DATA" or m.get_srcComponent() != self.mav.MAV_COMP_ID_AUTOPILOT1:
            return   # only the autopilot's own messages count (not the VIO bridge's, not a GCS's)
        if self.target is not None and m.get_srcSystem() != self.target[0]:
            return
        self.t_rx = time.monotonic()
        if t == "HEARTBEAT":
            if m.type == self.mav.MAV_TYPE_GCS:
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
            p = np.array([m.x, m.y, m.z], dtype=float)
            if np.all(np.isfinite(p)):
                with self._lock:
                    self.hist.append((time.time(), p))
                self.t_pos = time.monotonic()
        elif t == "ATTITUDE":
            if all(math.isfinite(v) for v in (m.roll, m.pitch, m.yaw)):
                self.att = (m.roll, m.pitch, m.yaw)
                self.t_att = time.monotonic()
        elif t == "EXTENDED_SYS_STATE":
            self.in_air = m.landed_state == self.mav.MAV_LANDED_STATE_IN_AIR
        elif t == "STATUSTEXT":
            print(f"PX4: {m.text}")

    HEARTBEAT_TIMEOUT_S = 3.0   # PX4 sends one a second: allow two to go missing
    DATA_TIMEOUT_S = 0.5        # position / attitude (requested at 50 Hz) older than this: not usable

    def ok(self):
        """PX4 is there and its position and attitude are current. Not ok: nothing is streamed (PX4's
        Offboard-loss failsafe takes over) and the controller gets no state (it holds, then gives up)."""
        now = time.monotonic()
        return (self.target is not None and now - self.t_heard < self.HEARTBEAT_TIMEOUT_S
                and now - self.t_rx < self.DATA_TIMEOUT_S and now - self.t_pos < self.DATA_TIMEOUT_S
                and now - self.t_att < self.DATA_TIMEOUT_S and bool(self.hist) and self.att is not None)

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


def _r(x, n=4):
    """Round a number / vector for the log (None stays None)."""
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v, n) for v in x]
    return round(float(x), n)


def log_header(params, dry, mavlink):
    """The log's first line: the gains it ran with (real.plot_hover replays the controller with them)."""
    return dict(header=True, params=asdict(params), dry=dry, mavlink=mavlink, t=round(time.time(), 3))


def log_record(now, st, meas, ctl, vs, cmd_b, dry):
    """One log line per measurement (real.plot_hover reads them):
      t, the status (state, err_mm, d, d_ref, note...), dry
      m      rod_servo's datagram as received (tag_cam, ref_cam, n_cam, d, t...): the controller can be replayed
      sp     the setpoint (NED); pos, att: PX4's latest position, attitude; cmd_frd (dry run): setpoint - pos,
             body FRD
      ctl    the control internals of this frame (HoverController.dbg), while active:
               pos_f   PX4's position at the frame's time (what the control used), att (roll, pitch, yaw)
               fwd / right / down   the wall frame in NED (into the wall; the in-plane axes, ~camera x / y)
               off     where the camera says the vehicle is off the hold point along fwd / right / down (m):
                       distance_m off the wall, the tag where it was at the click -- raw, None if not measured
               pid     [P, I, D] per axis (depth, right, down; m of displacement), disp: their sum in NED"""
    sp = ctl.setpoint
    dbg = ctl.dbg
    if dbg is not None:
        dbg = {k: (_r(v, 5) if k not in ("pid", "hold") else v) for k, v in dbg.items()}
        if dbg.get("hold") is not None:
            dbg["hold"] = dict(pos=_r(dbg["hold"]["pos"]), d0=_r(dbg["hold"]["d0"]),
                               pos_click=_r(dbg["hold"].get("pos_click")))
    return dict(t=round(now, 3), **st, meas_t=meas.get("t"), dry=dry, m=meas,
                sp=None if sp is None else _r(sp[0]),
                pos=None if vs is None else _r(vs["pos"]), att=None if vs is None else _r(vs["att"], 5),
                cmd_frd=None if cmd_b is None else _r(cmd_b), ctl=dbg,
                yaw0=None if ctl.yaw is None else round(float(ctl.yaw), 5))


def viz_from_record(rec):
    """real.hover_viz's frame, from a log record (log_record; live, and when a log is replayed): along the
    wall frame (fwd = into the wall, right, down; m):
      dev   PX4: the vehicle's position minus the hold point (where it was when the loops started, moved
            along the wall normal as the depth reference ramps) -- PX4's word for how far off it is
      cam   the camera's word for the same (from the tag and the depth wall)
      cmd   the correction: the PIDs' displacement (what the setpoint adds to the position)
    None while the loops aren't running (or an axis not measured)."""
    c = rec.get("ctl")
    note = rec.get("note") or ""
    if note.startswith("DRY cmd"):   # run() puts the dry run's command in front of the controller's note
        note = note.split("; ", 1)[1] if "; " in note else ""
    out = dict(t=rec["t"], state=rec.get("state"), dry=rec.get("dry"), px4=rec.get("px4"),
               session=rec.get("session"), note=note, reason=rec.get("reason") or "",
               d=rec.get("d"), d_ref=rec.get("d_ref"), dev=None, cam=None, cmd=None, yaw_deg=None)
    if c is None:
        return out
    B = np.array([c["fwd"], c["right"], c["down"]], dtype=float)
    hold = c.get("hold")
    if hold is not None and c.get("pos_f") is not None:
        p = np.asarray(c["pos_f"], float)
        dev = B @ (p - np.asarray(hold["pos"], float))
        if c.get("d_ref") is not None and hold.get("d0") is not None:
            dev[0] -= hold["d0"] - c["d_ref"]   # the hold point moved toward the wall as d_ref ramped
        if hold.get("pos_click") is not None:
            # in the wall plane the hold point is where the tag was at the click (~1 s before the loops
            # start): from the click, as the camera's reference. The depth reference is set when they start
            dev[1:] = (B @ (p - np.asarray(hold["pos_click"], float)))[1:]
        out["dev"] = _r(dev)
    out["cam"] = [None if x is None else round(x, 4) for x in c.get("off_ref") or [None] * 3]
    if c.get("disp") is not None:
        out["cmd"] = _r(B @ np.asarray(c["disp"], float))
    att = rec.get("att") or c.get("att")
    if att is not None and rec.get("yaw0") is not None:
        out["yaw_deg"] = round(math.degrees((att[2] - rec["yaw0"] + math.pi) % (2 * math.pi) - math.pi), 2)
    return out


def run(args):
    # docker stop (SIGTERM) and a closed terminal (SIGHUP) as Ctrl-C: hand the drone back first
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGHUP, _interrupt)
    params = HoverParams(**{k: getattr(args, k) for k in asdict(HoverParams()) if hasattr(args, k)})
    ctl = HoverController(params, exit_mode=args.exit_mode)
    dry = args.dry_run
    if not args.mavlink.strip():   # compose passes "${HOVER_MAVLINK_URL:-}": empty when it isn't set
        raise SystemExit("no PX4 link: set HOVER_MAVLINK_URL to the Cube link (or --mavlink ...)")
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
        log.write(json.dumps(log_header(params, dry, args.mavlink)) + "\n")
        print(f"log: {log.name}  (plot: python -m real.plot_hover {log.name})")
    viz = None   # hover_viz on the ground station: it subscribes (a datagram to --viz-port, every second),
    #              each measurement's viz_from_record goes back to it until it has been silent VIZ_SUB_S
    if args.viz_port:
        viz = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        viz.bind(("0.0.0.0", args.viz_port))
        viz.setblocking(False)
    viz_peer, t_viz_sub = None, -math.inf
    stop = threading.Event()
    lock = threading.Lock()
    alive = dict(t=time.monotonic())   # the main loop's watchdog: it runs every <= 50 ms (socket timeout)

    def stream():
        """Setpoints at --rate, whatever the camera does; mode requests every 0.5 s while wanted.
        Stops sending (PX4's Offboard-loss failsafe takes over) while PX4's state isn't current
        (Vehicle.ok), the main loop has stalled (watchdog), or the setpoint isn't finite."""
        t_mode = -math.inf
        stalled = False
        while not stop.is_set():
            with lock:
                sp, want, mode = ctl.setpoint, ctl.want_mode, veh.mode
            late = time.monotonic() - alive["t"]
            if late > args.watchdog_s:
                if not stalled:
                    print(f"wall_hover: main loop stalled ({late:.1f} s): setpoints stopped", flush=True)
                stalled = True
            elif stalled:
                print("wall_hover: main loop running again", flush=True)
                stalled = False
            finite = sp is not None and bool(np.all(np.isfinite(sp[0]))) and math.isfinite(sp[1])
            if finite and not stalled and veh.ok() and not dry:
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
            alive["t"] = time.monotonic()
            meas = None
            try:
                data, peer = sock.recvfrom(65536)
                meas = json.loads(data)
                if not isinstance(meas, dict):
                    raise ValueError(f"not a JSON object: {type(meas).__name__}")
            except socket.timeout:
                pass
            except (OSError, ValueError) as e:
                meas = None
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
            if viz is not None:
                while True:
                    try:
                        _, addr = viz.recvfrom(1024)
                    except (BlockingIOError, InterruptedError):
                        break
                    except OSError:
                        continue
                    if addr != viz_peer:
                        print(f"hover_viz: streaming to {addr[0]}:{addr[1]}", flush=True)
                    viz_peer, t_viz_sub = addr, now
            viz_on = viz_peer is not None and now - t_viz_sub < VIZ_SUB_S
            if meas is not None and (log is not None or viz_on):
                rec = log_record(now, st, meas, ctl, veh.state(), cmd_b, dry)
                if log is not None:
                    log.write(json.dumps(rec) + "\n")
                if viz_on:
                    try:
                        viz.sendto(json.dumps(viz_from_record(rec)).encode(), viz_peer)
                    except OSError:
                        pass   # the link is down: never the control's problem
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
        if viz is not None:
            viz.close()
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
    the camera 15 cm beyond --distance-m: HOVER brings it there and onto the reference, through
    gusts and an estimate that drifts; then the failsafes: tag hidden (hold, then exit), too close
    (back off), depth gone up close (blind back-off), garbage measurements, rod_servo silent (hold
    where it is), a tag off the depth wall, a short tag jump, PX4's state lost, HOVER off, the
    pilot taking over."""
    rng = np.random.default_rng(0)
    yaw = math.radians(90.0)                      # facing east
    wall_e = 2.9                                   # wall plane: east = 2.9 (NED y)
    tag_w = np.array([0.0, wall_e, -1.4])          # the reference tag point (NED)
    r_nc = rot_ned_body(0, 0, yaw) @ R_BODY_CAM_FORWARD
    cam_off = np.array([0.0, 0.713, 0.10])         # camera from the body centre (NED, facing east)

    D = HoverParams().distance_m

    def run_case(name, script, t_end=40.0, expect=None):
        logs = []
        ctl = HoverController(HoverParams(), log=logs.append)
        cam0 = np.array([0.03, wall_e - (D + 0.15), -1.38])   # camera 15 cm beyond D, 3 cm right, 2 cm high
        veh = _SimVehicle(cam0 - cam_off, yaw, rng)
        ref_cam = None
        out = dict(errs=[], states=[], logs=logs, ctl=ctl, veh=veh, sps=[])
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
                if ref_cam is None:   # click pose: on the tag, D + 0.15 out
                    ref_cam = r_nc.T @ (tag_w - (np.array([0.0, wall_e - (D + 0.15), -1.40])))
                if ev.get("tag_shift") is not None:   # a wrong tag point (in the camera frame)
                    p_tag = p_tag + np.asarray(ev["tag_shift"])
                m = dict(t=t, engage=ev.get("engage", True), session=ev.get("session", 1), tag_id=19,
                         ref_cam=ref_cam.tolist(), tag_cam=None if ev.get("hide_tag") else p_tag.tolist(),
                         n_cam=None if ev.get("no_depth") or d < 0.2 else (r_nc.T @ np.array([0, -1.0, 0])).tolist(),
                         d=None if ev.get("no_depth") or d < 0.2 else d,
                         ahead=0.0 if ev.get("no_depth") or d < 0.2 else d)
                if ev.get("garbage"):   # NaN / inf / nonsense in every field
                    m.update(d=float("nan"), n_cam=[0.0, float("inf"), -1.0], tag_cam=[float("nan")] * 3,
                             ref_cam="x", t=float("nan"), ahead=float("-inf"))
                if not ev.get("silent"):
                    lat.append((t + 0.06, m))
            while lat and lat[0][0] <= t:
                meas = lat.popleft()[1]
            if ev.get("pilot"):
                veh.mode = "POSCTL"
            ctl.update(t, meas, None if ev.get("no_px4") else veh.state())
            out["sps"].append((t, None if ctl.setpoint is None else ctl.setpoint[0].copy()))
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
    d_mean = float(np.mean(e[:, 1] - D))
    d_rms = float(np.sqrt(np.mean((e[:, 1] - D) ** 2)))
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

    # 3: pushed too close (a shove into the wall, to ~0.2 m), backs off
    t_push = (D - 0.15) / 0.4
    o = run_case("close", lambda t, v: dict(push=np.array([0, 0.4, 0]) if 20 < t < 20 + t_push else np.zeros(3)),
                 45.0)
    dmin = min(x[1] for x in o["errs"] if x[0] > 19)
    checks += [("too close: backed off and recovered", any("backing off" in l for l in o["logs"])
                and abs(o["errs"][-1][1] - D) < 0.01 and o["ctl"].state == "active")]
    print(f"  too close: closest {dmin * 1e3:.0f} mm, end {o['errs'][-1][1] * 1e3:.0f} mm")

    # 4: depth gone up close: blind back-off, then the depth returns
    # shoved to ~0.27 m, then the depth drops out for 2 s (as if under the D435's minimum range)
    t_push = (D - 0.22) / 0.4
    t0b = 19.0 + t_push
    o = run_case("blind", lambda t, v: dict(no_depth=t0b < t < t0b + 2.0,
                                            push=np.array([0, 0.4, 0]) if 19.0 < t < t0b else np.zeros(3)), 45.0)
    d_lost = [x[1] for x in o["errs"] if t0b < x[0] < t0b + 0.1]
    checks += [("depth lost up close: backed off blind and recovered",
                any("depth lost up close" in l for l in o["logs"]) and o["ctl"].state == "active"
                and abs(o["errs"][-1][1] - D) < 0.01)]
    print(f"  depth lost at {np.mean(d_lost) * 1e3:.0f} mm, end {o['errs'][-1][1] * 1e3:.0f} mm")

    def moved(o, t0, t1, axis=None):
        """How far the camera moved between t0 and t1 (axis: 1 depth, 2 / 3 in-plane; None: all)."""
        a = next(x for x in o["errs"] if x[0] >= t0)
        b = next(x for x in o["errs"] if x[0] >= t1)
        if axis is None:
            return float(np.linalg.norm(np.subtract(b[1:], a[1:])))
        return abs(b[axis] - a[axis])

    # 7: garbage (NaN / inf / nonsense) in every field for 2 s: rejected, the vehicle held, nothing non-finite
    o = run_case("garbage", lambda t, v: dict(garbage=20 < t < 22), 26.0)
    finite = all(sp is None or np.all(np.isfinite(sp)) for _, sp in o["sps"])
    checks += [("garbage measurements: rejected, setpoint always finite, held",
                finite and moved(o, 20.4, 22.0) < 0.01 and o["ctl"].state == "active"
                and any("rejected" in l for l in o["logs"]))]

    # 8: rod_servo silent right after a shove away from the wall (the last command: back toward it):
    # held where it is, not flown on to the last setpoint
    o = run_case("silent", lambda t, v: dict(push=np.array([0, -0.3, 0]) if 19.5 < t < 20.0 else np.zeros(3),
                                             silent=19.94 < t < 21.5), 40.0)
    m8 = moved(o, 20.4, 21.5, axis=1)
    checks += [("rod_servo silent: holds where it is (not the last setpoint), then recovers",
                m8 < 0.015 and o["ctl"].state == "active" and abs(o["errs"][-1][1] - D) < 0.01)]
    print(f"  silent 1.5 s after a shove: moved {m8 * 1e3:.1f} mm toward / away from the wall while silent")

    # 9: tag point 10 cm off the depth wall (and 5 cm sideways) for 2 s: inconsistent, held
    o = run_case("offwall", lambda t, v: dict(tag_shift=[0.05, 0.0, 0.10] if 20 < t < 22 else None), 26.0)
    checks += [("tag off the depth wall: not followed (held)", moved(o, 20.3, 22.0, axis=2) < 0.01
                and o["ctl"].state == "active")]

    # 10: a wrong tag point 8 cm sideways for 0.3 s (< jump_frames): not followed
    o = run_case("jump", lambda t, v: dict(tag_shift=[0.08, 0.0, 0.0] if 20 < t < 20.3 else None), 24.0)
    checks += [("a short tag jump: not followed", moved(o, 20.0, 21.0, axis=2) < 0.005)]

    # 11: no usable PX4 state for 4 s: gives up (PX4's own failsafe flies meanwhile)
    o = run_case("nopx4", lambda t, v: dict(no_px4=t > 20), 25.0)
    checks += [("PX4 state lost: gives up", o["ctl"].state == "off" and "no usable state" in o["ctl"].reason)]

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
    ap.add_argument("--watchdog-s", type=float, default=0.5,
                    help="the main loop silent this long: stop sending setpoints (PX4's failsafe takes over)")
    ap.add_argument("--exit-mode", default="POSCTL", choices=("POSCTL", "HOLD"), help="mode to hand back in")
    ap.add_argument("--log", metavar="DIR", default=None, help="JSON line per measurement: errors, setpoint")
    ap.add_argument("--viz-port", type=int, default=VIZ_PORT,
                    help="UDP port (all interfaces) real.hover_viz subscribes on, to watch the control live; 0: off")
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
