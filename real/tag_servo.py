"""Touch AprilTag grid points perpendicular to the surface, one after another,
in the order they are clicked.

Two tag36h11 tags on a flat target (so101.apriltag_grid) give the full 6D
pose of the target: the reference tag's frame holds a grid of contact points,
and the second tag keeps that frame alive and steadier while the arm hides
one of them. Through the camera->robot calibration the pose goes to the robot
base frame, where:
  - the tag plane is the wall the arm must stay clear of (so101.wall_collision),
  - each grid point is a contact target with the tag normal as its approach.

Clicking circles queues them as targets #1, #2, ... For each one, in order:
  transit   wall-safe joint path to a pre-contact pose --standoff out along the
            normal (re-planned while the target moves more than --replan-m)
  approach  straight in along the normal, tool axis held on it, to --contact-offset
            from the surface (0 = touch)
  dwell     hold at contact for --dwell-s
  retreat   straight back out along the same line
then on to the next target; with the queue empty the arm holds there and goes
home after --home-after-s. The contact pose is solved first, with the gripper
axis as close to the inward normal as the 5-DOF arm allows (exactly
perpendicular in line with the arm, about 10 deg off 5 cm to the side at
30 cm); targets out of the arm's reach, or that it can only reach more than
--max-angle-deg off perpendicular, are skipped at once, the reason printed and
shown on the video for a few seconds. The pre-contact pose follows from the
contact pose by backing out along the normal, so the last move in is a pure
line. Planning runs in a worker process: the arm holds while it plans, and the
video keeps going.

The target may move: the tag pose is filtered (--smoothing), and the wall and
transit path follow it. During the final approach and dwell the line is
frozen; if the target moves more than --abort-m the arm backs out and tries
again.

Controls (video window):
  left click   queue a grid point as the next target (click a queued one to remove it)
  u / c        remove the last target / clear all (the arm backs out and holds)
  trackbars    spacing (locked while targets are queued), radius, grid size
  Esc          back out, step home, quit (SIGTERM does the same)

Remote operation: as real.visual_servo, with --remote taking commands from
real.ground_station. A click there queues the grid point under it; the #
buttons are the queued targets (#n moves target n to the front); RELEASE
clears the queue (the arm backs out, then goes home after --home-after-s);
STOP clears it and goes home now; TELEOP and the RC trigger work the same.
The ground station's sliders set the spacing, radius and grid size like the
trackbars (spacing locked while targets are queued).

    conda activate lerobot
    python -m real.tag_servo                  # local window
    python -m real.tag_servo --remote udp:5005 --video-out raw:5600 --display none
"""

import argparse
import math
import multiprocessing
import os
import signal
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from so101.apriltag_grid import (PAIR_PATH, AprilTagDetector, TagPairLocalizer,
                                 _no_pose_message, _text, build_grid, draw_grid, draw_tags,
                                 load_calibration, nearest_point, start_color_pipeline)
from so101.camera_config import COLOR_MODE
from so101.ik import Chain, ik, ik_approach
from so101.wall_collision import (ArmCollisionModel, Wall, densify, plan_contact, plan_line,
                                  plan_to_joints)

WIN = "Tag servo"


# ------------------------------------------------------------------ targets


@dataclass
class Target:
    n: int          # number shown on screen and on the ground station's buttons
    i: int          # grid index along tag +X
    j: int          # grid index along tag +Y
    fails: int = 0  # consecutive planning failures


class TargetQueue:
    """Clicked grid points, in the order they will be touched."""

    def __init__(self):
        self.items = []
        self._next_n = 1

    @property
    def front(self):
        return self.items[0] if self.items else None

    def numbers(self):
        return [t.n for t in self.items]

    def toggle(self, i, j):
        """Queue (i, j), or remove it if already queued. Returns (target, added)."""
        for t in self.items:
            if (t.i, t.j) == (i, j):
                self.items.remove(t)
                return t, False
        t = Target(self._next_n, i, j)
        self._next_n += 1
        self.items.append(t)
        return t, True

    def select(self, n):
        """Move target n to the front. False if there is no such target."""
        for t in self.items:
            if t.n == n:
                self.items.remove(t)
                self.items.insert(0, t)
                return True
        return False

    def remove(self, target):
        if target in self.items:
            self.items.remove(target)

    def pop_last(self):
        return self.items.pop() if self.items else None

    def clear(self):
        had = bool(self.items)
        self.items.clear()
        return had


# ------------------------------------------------------------- tag pose


@dataclass
class TagFrame:
    """Reference-tag frame in the robot base frame: x_base = R @ x_tag + t."""
    R: np.ndarray
    t: np.ndarray

    @property
    def normal(self):
        """Surface normal, out of the printed face (toward the camera)."""
        return self.R[:, 2]

    def point(self, i, j, spacing_m):
        return self.R @ np.array([i * spacing_m, j * spacing_m, 0.0]) + self.t


def _rot_angle(Ra, Rb):
    return math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0)))


def _orthonormal(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


class PoseFilter:
    """EMA on the tag frame (position, and rotation re-orthonormalized), with
    single-frame outliers rejected: a pose that jumps more than max_jump_m /
    max_jump_deg is ignored until it has persisted for accept_frames."""

    def __init__(self, smoothing=0.3, max_jump_m=0.05, max_jump_deg=20.0, accept_frames=5):
        self.alpha = smoothing
        self.max_jump_m, self.max_jump = max_jump_m, math.radians(max_jump_deg)
        self.accept_frames = accept_frames
        self.frame = None
        self._jumps = 0

    def reset(self):
        self.frame, self._jumps = None, 0

    def update(self, R, t):
        if self.frame is None:
            self.frame = TagFrame(np.array(R, float), np.array(t, float))
            return self.frame
        f = self.frame
        if (np.linalg.norm(t - f.t) > self.max_jump_m or _rot_angle(f.R, R) > self.max_jump):
            self._jumps += 1
            if self._jumps < self.accept_frames:
                return f
            self.frame, self._jumps = TagFrame(np.array(R, float), np.array(t, float)), 0
            return self.frame
        self._jumps = 0
        a = self.alpha
        self.frame = TagFrame(_orthonormal((1 - a) * f.R + a * R), (1 - a) * f.t + a * t)
        return self.frame


# ------------------------------------------------------------- sequencer


@dataclass
class ServoParams:
    spacing_m: float = 0.05
    standoff_m: float = 0.05
    contact_offset_m: float = 0.005
    max_angle_deg: float = 15.0
    clearance_m: float = 0.03
    replan_m: float = 0.01
    abort_m: float = 0.01
    dwell_s: float = 1.0
    home_after_s: float = 3.0
    step_rad: float = math.radians(1.0)
    line_step_rad: float = math.radians(0.5)
    max_lag_rad: float = math.radians(10.0)
    wall_update_m: float = 0.003
    wall_update_deg: float = 2.0
    max_plan_fails: int = 3
    note_s: float = 5.0          # how long a skipped target's reason stays on screen


def plan_target(model, q, point, params, q_home, q_prev_goal, seed):
    """Plan a touch of `point`, or say why not: (plan, None) or (None, (why, final)).

    Self-contained, so it can run in the planner process. A point the arm can't
    reach, or can only aim at more than --max-angle-deg off perpendicular, is
    final: retrying on the same board gives the same answer. A missing wall-safe
    path may clear up as the arm or the board moves, so it is retried. The
    position-only reach check comes first because it is quick (~0.2 s on the
    Jetson), while a failing plan_contact tries every seed (~5 s)."""
    chain, n, p = model.chain, model.wall.n, params
    contact = point + p.contact_offset_m * n
    _, ok, err = ik(chain, contact, q0=q, restarts=4)
    if not ok:
        return None, (f"out of reach ({err * 1000:.0f} mm short)", True)
    plan = plan_contact(chain, model, q, point, n, p.standoff_m, p.contact_offset_m, q_home=q_home,
                        q_prev_goal=q_prev_goal, max_angle_deg=p.max_angle_deg,
                        rng=np.random.default_rng(seed))
    if plan is not None:
        return plan, None
    _, ok, err, angle = ik_approach(chain, contact, -n, restarts=6)
    if not ok:
        return None, (f"out of reach ({err * 1000:.0f} mm short)", True)
    if math.degrees(angle) > p.max_angle_deg:
        return None, (f"best aim {math.degrees(angle):.0f} deg off perpendicular > --max-angle-deg", True)
    return None, ("no wall-safe path", False)


class InlinePlanner:
    """Runs plans right away, in this process (the offline self-test). main() uses a
    one-worker process pool instead, so the video keeps going while it plans."""

    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future

    def shutdown(self, **_):
        pass


class ContactSequencer:
    """Touches the queued targets one after another; no hardware, so it can be
    tested offline. Call tick() every frame with the measured joints and the
    filtered tag frame (None while the tag is not seen); it returns the joint
    command to send, or None to hold the last one.

    States: idle, planning (waiting on the planner, arm holding), transit,
    approach, dwell, retreat (after a contact), backout (aborted approach, back
    along the line), home.
    """

    def __init__(self, chain, params, q_home=None, rng=None, log=print, planner=None):
        self.chain, self.p, self.q_home = chain, params, q_home
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.log = log
        self.planner = planner if planner is not None else InlinePlanner()
        self.pending = None      # (future, contact point, model) of the plan being made
        self.note, self.t_note = None, 0.0  # last skipped target's reason, for the HUD
        self.state = "idle"
        self.path, self.i = None, 0
        self.target = None       # Target being worked on
        self.point = None        # its contact point (base frame) when last planned
        self.normal = None
        self.angle_deg = None    # tool axis off perpendicular at contact, for the HUD
        self.q_goal = None       # last transit goal, seeds the next IK
        self.model = None        # ArmCollisionModel of the tag plane
        self.wall_refused = False
        self.at_home = True
        self.last_active = time.time()
        self.lost_since = None   # tag not seen since (during transit)
        self.go_home = False
        self.t_dwell = 0.0

    # --- wall from the tag plane

    def _update_wall(self, frame):
        n, p0 = frame.normal, frame.t
        if n @ (np.zeros(3) - p0) <= 0:
            if not self.wall_refused:
                self.log("the tag faces away from the arm -- not touching it")
            self.wall_refused, self.model = True, None
            return False
        if self.wall_refused:
            self.log("the tag faces the arm again")
        self.wall_refused = False
        old = self.model.wall if self.model is not None else None
        if (old is not None and abs(old.distance(p0)) <= self.p.wall_update_m
                and math.degrees(math.acos(min(1.0, float(old.n @ n)))) <= self.p.wall_update_deg):
            return False
        self.model = ArmCollisionModel(self.chain, Wall(n, p0), clearance=self.p.clearance_m,
                                       tip_clearance=self.p.contact_offset_m / 2)
        return True

    # --- paths

    def _start(self, state, waypoints, step):
        self.state, self.path, self.i = state, densify(waypoints, step), 1

    def _advance(self, q):
        """Next command along the path (all joints together), waiting while the arm lags."""
        if self.i < len(self.path) and np.max(np.abs(q - self.path[self.i - 1])) <= self.p.max_lag_rad:
            self.i += 1
        return self.path[min(self.i, len(self.path)) - 1]

    @property
    def _done(self):
        return self.path is not None and self.i >= len(self.path)

    def _request_plan(self, q, frame, target, queue):
        """Hand the target to the planner and hold the arm until the plan is in."""
        point = frame.point(target.i, target.j, self.p.spacing_m)
        future = self.planner.submit(plan_target, self.model, q, point, self.p, self.q_home,
                                     self.q_goal, int(self.rng.integers(2 ** 32)))
        self.state, self.path, self.target = "planning", None, target
        self.pending = (future, point, self.model)
        return self._poll_plan(q, queue)  # the inline planner is done already

    def _poll_plan(self, q, queue):
        future, point, model = self.pending
        if not future.done():
            return None
        self.pending, target = None, self.target
        self.state, self.target = "idle", None
        try:
            plan, failure = future.result()
        except Exception as e:  # the planner process died: treat it like a failed plan
            plan, failure = None, (f"planner error: {e!r}", False)
        if plan is not None and self.model is not model and not self.model.check_path(
                [q] + list(plan["transit"]["waypoints"])):
            plan, failure = None, ("the wall moved while planning", False)
        if plan is None:
            why, final = failure
            target.fails += 1
            self.log(f"target #{target.n} ({target.i:+d},{target.j:+d}): {why}")
            if final or target.fails >= self.p.max_plan_fails:
                self.log(f"target #{target.n}: skipped")
                self.note, self.t_note = f"#{target.n} skipped: {why}", time.time()
                queue.remove(target)
            return None
        target.fails = 0
        self.target, self.point, self.normal = target, point, model.wall.n.copy()
        self.angle_deg, self.q_goal = plan["angle_deg"], plan["q_pre"]
        self._start("transit", plan["transit"]["waypoints"], self.p.step_rad)
        self.at_home = False
        self.log(f"target #{target.n} ({target.i:+d},{target.j:+d}): {plan['transit']['kind']} "
                 f"transit, contact {plan['angle_deg']:.1f} deg off perpendicular, "
                 f"standoff {plan['standoff_m'] * 100:.1f} cm")
        return self._advance(q)

    def _plan_home(self, q):
        if self.q_home is None:
            self.log("no home pose saved -- holding")
            return False
        plan = (plan_to_joints(self.chain, self.model, q, self.q_home) if self.model is not None
                else dict(waypoints=[q, self.q_home], kind="direct (no wall)"))
        if plan is None:
            self.log("no wall-safe path home -- holding")
            return False
        self._start("home", plan["waypoints"], self.p.step_rad)
        self.log("returning home")
        return True

    def _back_out(self):
        """Reverse along the approach line from where the command is now."""
        line = self.path[:min(self.i, len(self.path))][::-1]
        self.state, self.path, self.i = "backout", line, 1

    # --- control

    def cancel(self):
        """Drop any motion (e.g. teleop takes over); the arm holds."""
        self.state, self.path, self.target, self.pending = "idle", None, None, None
        self.go_home = False
        self.at_home = False
        self.last_active = time.time()

    def request_home(self):
        self.go_home = True

    def describe(self):
        if self.state == "idle":
            text = "home" if self.at_home else "hold"
        elif self.target is not None and self.state != "home":
            text = f"{self.state} #{self.target.n}"
        else:
            text = self.state
        if self.note is not None and time.time() - self.t_note < self.p.note_s:
            text += f"  ({self.note})"
        return text

    def tick(self, now, q, frame, queue):
        q = np.asarray(q, dtype=float)
        if frame is not None:
            wall_moved = self._update_wall(frame)
        else:
            wall_moved = False
        front = queue.front
        st = self.state

        if st in ("approach", "dwell"):
            moved = (frame is not None and np.linalg.norm(
                frame.point(self.target.i, self.target.j, self.p.spacing_m) - self.point) > self.p.abort_m)
            if self.go_home or front is not self.target or moved:
                self.log(f"target #{self.target.n}: "
                         + ("target moved -- " if moved else "") + "backing out")
                if st == "dwell":
                    self.state = "backout"  # path is the reversed approach already
                    self.path, self.i = self.path[::-1], 1
                else:
                    self._back_out()
                st = self.state

        if st == "planning":
            if self.go_home or front is not self.target or self.model is None:
                # Released, reordered or the tag turned away: the plan is no longer
                # wanted (the worker finishes it and the result is dropped).
                self.state, self.target, self.pending = "idle", None, None
                st = "idle"
            else:
                return self._poll_plan(q, queue)

        if st == "idle":
            if self.go_home:
                self.go_home = False
                if not self.at_home and self._plan_home(q):
                    return self._advance(q)
                return None
            if front is not None and frame is not None and self.model is not None:
                return self._request_plan(q, frame, front, queue)
            if not self.at_home and now - self.last_active > self.p.home_after_s:
                self.last_active = now  # retry after another home_after_s if this fails
                if self._plan_home(q):
                    return self._advance(q)
            return None

        if st == "transit":
            if self.go_home or front is not self.target or self.model is None:
                self.state, self.path, self.target = "idle", None, None
                if self.go_home:
                    self.go_home = False
                    return self._advance(q) if self._plan_home(q) else None
                if self.model is None:
                    return None  # tag turned away: hold
                return self.tick(now, q, frame, queue)  # plan to the new front from here
            if frame is None:
                self.lost_since = self.lost_since or now
                if now - self.lost_since > self.p.home_after_s:
                    self.log(f"target #{self.target.n}: tags lost -- going home, target kept")
                    self.lost_since, self.state, self.path, self.target = None, "idle", None, None
                    return self._advance(q) if self._plan_home(q) else None
                return None  # hold until the tags are back
            self.lost_since = None
            point = frame.point(self.target.i, self.target.j, self.p.spacing_m)
            unsafe = wall_moved and not self.model.check_path([q] + self.path[self.i:])
            if unsafe or np.linalg.norm(point - self.point) > self.p.replan_m:
                self.log(f"target #{self.target.n}: "
                         + ("wall moved into the path" if unsafe else "target moved") + " -- replanning")
                return self._request_plan(q, frame, self.target, queue)
            cmd = self._advance(q)
            if self._done:
                # Fresh line onto the latest contact point, tool axis along the normal,
                # from the commanded pre-contact pose (the executor waits for the arm).
                self.point, self.normal = point, self.model.wall.n.copy()
                line = plan_line(self.chain, self.model, self.path[-1],
                                 point + self.p.contact_offset_m * self.normal, -self.normal)
                if line is None:
                    self.log(f"target #{self.target.n}: no straight approach from here -- replanning")
                    self.state, self.path = "idle", None
                    return None
                self.angle_deg = line["angle_deg"]
                self._start("approach", line["waypoints"], self.p.line_step_rad)
            return cmd

        if st == "approach":
            cmd = self._advance(q)
            if self._done:
                self.state, self.t_dwell = "dwell", now
                self.log(f"target #{self.target.n}: contact")
            return cmd

        if st == "dwell":
            if now - self.t_dwell >= self.p.dwell_s:
                self.state, self.path, self.i = "retreat", self.path[::-1], 1
                return self._advance(q)
            return self.path[-1]

        if st in ("retreat", "backout"):
            cmd = self._advance(q)
            if self._done:
                if st == "retreat":
                    self.log(f"target #{self.target.n}: done")
                    queue.remove(self.target)
                self.state, self.path, self.target = "idle", None, None
                self.last_active = now
            return cmd

        if st == "home":
            if front is not None and frame is not None and not self.go_home:
                self.state, self.path = "idle", None  # a new target: plan from here
                return self.tick(now, q, frame, queue)
            self.go_home = False
            cmd = self._advance(q)
            if self._done:
                self.log("at home pose")
                self.state, self.path, self.at_home = "idle", None, True
            return cmd
        return None


# ------------------------------------------------------------------ main


def _draw_overlay(frame, grid, poses, localizer, loc, queue, seq, fps):
    labels = {(t.i, t.j): t.n for t in queue.items}
    active = (seq.target.i, seq.target.j) if seq.target is not None else None
    if grid is not None:
        draw_grid(frame, grid, list(labels), labels=labels, active=active)
    estimated = loc.pose if loc.source in ("aux", "held") else None
    draw_tags(frame, poses, localizer.ref_id, localizer.aux_id, estimated)
    if loc.pose is None:
        _text(frame, _no_pose_message(localizer), (10, 28), (0, 0, 255), 0.6)
    else:
        _text(frame, f"tags: {loc.source}", (10, 28), (0, 255, 0), 0.6)
    state = seq.describe()
    if seq.angle_deg is not None and seq.state in ("transit", "approach", "dwell"):
        state += f"  ({seq.angle_deg:.0f} deg off perpendicular)"
    if seq.wall_refused:
        state += "  [tag faces away from the arm]"
    _text(frame, f"arm: {state}", (10, 54), (255, 0, 255), 0.6)
    _text(frame, "queue: " + (" ".join(f"#{n}" for n in queue.numbers()) or "empty"),
          (10, 80), (255, 255, 255), 0.6)
    _text(frame, f"{fps:4.1f} fps", (frame.shape[1] - 100, 28), (255, 255, 255), 0.55)


def main():
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from real.home_pose import load_home, move_to_home
    from real.mavlink_trigger import FC_PORT, add_trigger_args, trigger_from_args
    from real.remote_link import open_command_link
    from real.teleop import GRIP_CAP, GRIP_STEP, TeleopFollower
    from real.video_stream import MjpegServer, RawFrameServer
    from real.visual_servo import CALIB_PATH, HEAVY_JOINTS_PID, PORT, ROBOT_ID

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("target")
    g.add_argument("--tag-size-mm", type=float, default=20.0, help="outer side of the black square (both tags)")
    g.add_argument("--ref-id", type=int, default=None, help="tag whose frame holds the grid")
    g.add_argument("--aux-id", type=int, default=None, help="second tag on the same board")
    g.add_argument("--pair-file", default=PAIR_PATH, help="learned aux-in-ref offset")
    g.add_argument("--relearn", action="store_true", help="ignore --pair-file and learn the offset again")
    g.add_argument("--hold-s", type=float, default=1.0, help="keep the grid this long after both tags vanish")
    g.add_argument("--spacing-mm", type=float, default=50.0)
    g.add_argument("--radius-mm", type=float, default=10.0, help="acceptance-disk radius (display)")
    g.add_argument("--half", type=int, default=2, help="grid points each side of the ref tag; 2 -> 5x5")
    g.add_argument("--smoothing", type=float, default=0.3,
                   help="EMA weight on the new tag pose (0-1, lower = smoother/slower)")
    g = p.add_argument_group("contact")
    g.add_argument("--standoff", type=float, default=0.05,
                   help="pre-contact distance (m) out along the normal; the last move in is straight")
    g.add_argument("--contact-offset", type=float, default=0.005,
                   help="stop this far (m) from the surface at contact; 0 touches it")
    g.add_argument("--max-angle-deg", type=float, default=15.0,
                   help="skip targets the arm can only reach more than this off perpendicular")
    g.add_argument("--dwell-s", type=float, default=1.0, help="hold at contact this long")
    g.add_argument("--clearance", type=float, default=0.03,
                   help="min distance (m) between the arm body and the tag plane")
    g.add_argument("--replan-m", type=float, default=0.01,
                   help="replan the transit when the target has moved more than this (m)")
    g.add_argument("--abort-m", type=float, default=0.01,
                   help="back out of the approach/contact if the target moves more than this (m)")
    g.add_argument("--home-after-s", type=float, default=3.0,
                   help="go home after this long with nothing to do (or the tags lost)")
    g = p.add_argument_group("motion")
    g.add_argument("--max-step-deg", type=float, default=1.0, help="per-tick joint change along a path")
    g.add_argument("--approach-step-deg", type=float, default=0.5,
                   help="per-tick joint change on the straight approach/retreat")
    g.add_argument("--teleop-step-deg", type=float, default=4.0)
    g.add_argument("--max-lag-deg", type=float, default=10.0,
                   help="pause along the path while a joint is further than this behind")
    g = p.add_argument_group("operation")
    g.add_argument("--remote", metavar="SPEC", default=None, help="ground station link, e.g. udp:5005")
    g.add_argument("--link-timeout-s", type=float, default=3.0)
    g.add_argument("--stream-port", type=int, default=None, help="MJPEG video at http://<host>:PORT/stream.mjpg")
    g.add_argument("--video-out", metavar="raw:PORT", default=None, help="raw BGRx frames for tools/hdmi_out.sh")
    g.add_argument("--display", choices=("window", "none"),
                   default="window" if os.environ.get("DISPLAY") else "none")
    g.add_argument("--port", default=PORT, help="serial port of the arm's motor bus")
    g.add_argument("--mavlink", metavar="DEVICE", default=FC_PORT or None)
    add_trigger_args(p)
    args = p.parse_args()
    raw_port = None
    if args.video_out:
        kind, _, port = args.video_out.partition(":")
        if kind != "raw" or not port.isdigit():
            p.error(f"--video-out {args.video_out!r}: expected raw:PORT")
        raw_port = int(port)
    if args.ref_id is not None and args.ref_id == args.aux_id:
        p.error("--ref-id and --aux-id must differ")
    calib = load_calibration(CALIB_PATH)
    if calib is None:
        raise SystemExit(f"no camera->robot calibration at {CALIB_PATH}; run real.calibrate_transform")
    Rc, tc = calib

    link = open_command_link(args.remote, args.link_timeout_s) if args.remote else None
    streamer = MjpegServer(args.stream_port) if args.stream_port else None
    raw_out = RawFrameServer(raw_port) if raw_port else None
    trigger = trigger_from_args(args.mavlink, args) if args.mavlink else None

    chain = Chain()
    robot = SO101Follower(SO101FollowerConfig(
        port=args.port, id=ROBOT_ID,
        max_relative_target=dict.fromkeys(
            chain.names, max(args.max_step_deg, args.teleop_step_deg) + args.max_lag_deg) | {"gripper": GRIP_CAP},
    ))
    robot.connect()
    with robot.bus.torque_disabled():
        for motor, (kp, ki, kd) in HEAVY_JOINTS_PID.items():
            robot.bus.write("P_Coefficient", motor, kp)
            robot.bus.write("I_Coefficient", motor, ki)
            robot.bus.write("D_Coefficient", motor, kd)
    home = load_home()
    move_to_home(robot, home=home, step_deg=args.max_step_deg)
    q_home = np.radians([home[f"{name}.pos"] for name in chain.names]) if home else None
    grip_home = home.get("gripper.pos") if home else None

    pipeline, profile = start_color_pipeline(*COLOR_MODE)
    import pyrealsense2 as rs
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    tag_size_m = args.tag_size_mm / 1000.0
    detector = AprilTagDetector(tag_size_m)
    localizer = TagPairLocalizer(tag_size_m, intr, args.ref_id, args.aux_id, args.hold_s,
                                 pair_path=None if args.relearn else args.pair_file)
    localizer.pair_path = args.pair_file
    if localizer.offset is None:
        print("Show both tags together for about a second to learn their offset.")
    pose_filter = PoseFilter(args.smoothing)

    params = ServoParams(spacing_m=args.spacing_mm / 1000.0, standoff_m=args.standoff,
                         contact_offset_m=args.contact_offset, max_angle_deg=args.max_angle_deg,
                         clearance_m=args.clearance, replan_m=args.replan_m, abort_m=args.abort_m,
                         dwell_s=args.dwell_s, home_after_s=args.home_after_s,
                         step_rad=math.radians(args.max_step_deg),
                         line_step_rad=math.radians(args.approach_step_deg),
                         max_lag_rad=math.radians(args.max_lag_deg))
    # Contact planning takes 1-7 s on the Jetson; in a worker process it no longer
    # freezes the video, and it gets a core of its own instead of sharing the GIL.
    # Spawned (not forked: the camera and link threads are running) and started
    # now, so the first click doesn't also wait for the worker to import.
    planner = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    planner.submit(math.sqrt, 0.0).result()
    seq = ContactSequencer(chain, params, q_home, planner=planner)
    queue = TargetQueue()

    obs = robot.get_observation()
    q_sent = q_home if q_home is not None else np.radians([obs[f"{n}.pos"] for n in chain.names])
    grip_cmd = float(obs["gripper.pos"])

    def send(q_arm, grip):
        nonlocal q_sent
        q_sent = q_arm
        robot.send_action({f"{name}.pos": float(np.degrees(v)) for name, v in zip(chain.names, q_arm)}
                          | {"gripper.pos": float(grip)})

    mode = "auto"
    teleop = TeleopFollower(np.degrees(chain.lower), np.degrees(chain.upper), args.teleop_step_deg,
                            args.max_step_deg, args.max_lag_deg) if link is not None else None
    started = link is None
    rc_ok, rc_why = trigger is None, "no trigger"
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append("SIGTERM"))

    spacing_mm = int(round(args.spacing_mm))
    clicks = []
    if args.display == "window":
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WIN, intr.width, intr.height)
        cv2.createTrackbar("spacing mm", WIN, spacing_mm, 300, lambda v: None)
        cv2.createTrackbar("radius mm", WIN, int(round(args.radius_mm)), 100, lambda v: None)
        cv2.createTrackbar("grid half", WIN, args.half, 8, lambda v: None)
        cv2.setMouseCallback(WIN, lambda ev, x, y, *_: clicks.append((x, y))
                             if ev == cv2.EVENT_LBUTTONDOWN else None)
    print("At home. " + ("Waiting for start from the ground station." if link else
                         "Click grid points to queue targets."))

    fps, t_prev, t_status = 0.0, time.time(), 0.0
    link_was_ok = False
    radius_m, half = args.radius_mm / 1000.0, args.half
    try:
        while not stop:
            frames = pipeline.wait_for_frames(5000)
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            h, w = color.shape[:2]

            if args.display == "window":
                pos = max(cv2.getTrackbarPos("spacing mm", WIN), 1)
                if pos != spacing_mm and queue.items:
                    print("spacing is locked while targets are queued (clear them first)")
                    cv2.setTrackbarPos("spacing mm", WIN, spacing_mm)
                elif pos != spacing_mm:
                    spacing_mm = pos
                    params.spacing_m = spacing_mm / 1000.0
                radius_m = cv2.getTrackbarPos("radius mm", WIN) / 1000.0
                half = cv2.getTrackbarPos("grid half", WIN)

            poses = detector.detect(color, intr)
            loc = localizer.update(poses, now)
            grid = (build_grid(loc.pose, params.spacing_m, radius_m, half, intr, tag_size_m)
                    if loc.pose is not None else None)
            frame = None
            if loc.pose is not None and loc.source != "held":
                frame = pose_filter.update(Rc @ loc.pose.R, Rc @ loc.pose.tvec + tc)
            elif loc.pose is None:
                pose_filter.reset()

            def pick(x, y):
                if grid is None:
                    return "no grid (tags not visible)"
                hit = nearest_point(grid, x, y)
                if hit is None:
                    return "no grid point there"
                t, added = queue.toggle(hit.i, hit.j)
                print(f"target #{t.n} ({t.i:+d},{t.j:+d}) " + ("queued" if added else "removed"))
                return "ok"

            def stop_arm(why):
                nonlocal started, mode
                print(f"{why} -- clearing the targets and returning home")
                queue.clear()
                seq.request_home()
                started = link is None
                mode = "auto"

            allowed = started and rc_ok
            for x, y in clicks:
                if allowed and mode == "auto":
                    pick(x, y)
            clicks.clear()

            cmds = link.poll() if link is not None else []
            results = {}
            for cmd in cmds:
                if cmd.op == "start":
                    if not rc_ok:
                        results[cmd.seq] = "rc stop"
                    else:
                        if not started:
                            print("remote: START -- click grid points")
                        started = True
                elif cmd.op in ("stop", "home"):
                    stop_arm("remote: STOP")
                elif cmd.op == "reset_wall":
                    pose_filter.reset()
                elif cmd.op == "grid":
                    if (cmd.spacing_mm is not None and max(round(cmd.spacing_mm), 1) != spacing_mm
                            and queue.items):
                        results[cmd.seq] = "spacing locked (clear the targets first)"
                    else:
                        if cmd.spacing_mm is not None:
                            spacing_mm = max(round(cmd.spacing_mm), 1)
                            params.spacing_m = spacing_mm / 1000.0
                        if cmd.radius_mm is not None:
                            radius_m = round(cmd.radius_mm) / 1000.0
                        if cmd.half is not None:
                            half = cmd.half
                        if args.display == "window":  # else the trackbars set them back next frame
                            cv2.setTrackbarPos("spacing mm", WIN, spacing_mm)
                            cv2.setTrackbarPos("radius mm", WIN, round(radius_m * 1000))
                            cv2.setTrackbarPos("grid half", WIN, half)
                        print(f"remote: grid {2 * half + 1}x{2 * half + 1}, spacing {spacing_mm} mm, "
                              f"radius {radius_m * 1000:.0f} mm")
                elif (cmd.op in ("select_at", "select_id") or cmd.mode == "teleop") and not (started and rc_ok):
                    results[cmd.seq] = "not started" if rc_ok else "rc stop"
                elif cmd.op in ("select_at", "select_id") and mode == "teleop":
                    results[cmd.seq] = "teleop mode"
                elif cmd.op == "select_at":
                    results[cmd.seq] = pick(cmd.u * w, cmd.v * h)
                elif cmd.op == "select_id":
                    results[cmd.seq] = "ok" if queue.select(cmd.id) else "no such id"
                elif cmd.op == "release":
                    if queue.clear():
                        print("remote: targets cleared")
                elif cmd.op == "mode" and cmd.mode == "teleop" and mode != "teleop":
                    leader = link.leader()
                    if leader is None or now - leader.t > args.link_timeout_s:
                        results[cmd.seq] = "no leader arm data"
                    else:
                        print("remote: TELEOP -- following the leader arm")
                        mode = "teleop"
                        queue.clear()
                        seq.cancel()
                        teleop.engage(np.append(np.degrees(q_sent), grip_cmd))
                elif cmd.op == "mode" and cmd.mode == "auto" and mode == "teleop":
                    print(f"remote: AUTO -- holding; home in {args.home_after_s:.0f} s unless a target is queued")
                    mode = "auto"
                    seq.cancel()
            link_ok = link is not None and link.link_ok(now)
            if link_was_ok and not link_ok:
                stop_arm(f"LINK LOST: no word from the ground station for {args.link_timeout_s:.0f} s")
            link_was_ok = link_ok
            if trigger is not None:
                requested, rc_why = trigger.poll()
                if requested != rc_ok:
                    rc_ok = requested
                    if not rc_ok:
                        stop_arm(f"flight controller: STOP ({rc_why})")
                    else:
                        print(f"flight controller: start allowed ({rc_why})")
            for cmd in cmds:
                link.ack(cmd.seq, results.get(cmd.seq, "ok"))

            obs = robot.get_observation()
            q = np.radians([obs[f"{name}.pos"] for name in chain.names])

            sent = False
            if mode == "teleop":
                leader = link.leader()
                if leader is None or now - leader.t > args.link_timeout_s:
                    stop_arm(f"TELEOP: no leader arm frames for {args.link_timeout_s:.0f} s")
                else:
                    cmd6 = teleop.update(np.degrees(q), leader.q, now - leader.t)
                    grip_cmd = cmd6[-1]
                    send(np.radians(cmd6[:-1]), grip_cmd)
                    sent = True

            grip_was = grip_cmd
            if mode != "teleop" and grip_home is not None:
                grip_cmd += float(np.clip(grip_home - grip_cmd, -GRIP_STEP, GRIP_STEP))
            if mode != "teleop":
                q_cmd = seq.tick(now, q, frame if allowed else None, queue)
                if q_cmd is not None:
                    send(q_cmd, grip_cmd)
                    sent = True
            if not sent and grip_cmd != grip_was:
                send(q_sent, grip_cmd)

            _draw_overlay(color, grid, poses, localizer, loc, queue, seq, fps)
            if link is not None and (cmds or now - t_status >= 0.5):
                t_status = now
                link.send_status(dict(
                    selected=seq.target.n if seq.target is not None else None,
                    target_visible=loc.pose is not None, visible=queue.numbers(),
                    plan=seq.describe(), wall=seq.model is not None,
                    started=started, rc="off" if trigger is None else "ok" if rc_ok else "stop",
                    mode=mode, teleop=teleop.state if mode == "teleop" else None,
                    teleop_err=round(teleop.err) if mode == "teleop" else None,
                    grid=dict(spacing_mm=spacing_mm, radius_mm=round(radius_m * 1000), half=half,
                              locked=bool(queue.items))))
            if streamer is not None:
                streamer.publish(color)
            if raw_out is not None:
                raw_out.publish(color)
            if args.display == "window":
                cv2.imshow(WIN, color)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    stop.append("Esc")
                elif key == ord("u") and allowed:
                    t = queue.pop_last()
                    if t is not None:
                        print(f"target #{t.n} removed")
                elif key == ord("c") and queue.clear():
                    print("targets cleared")

        # Esc / SIGTERM: back out of a contact first, then step home.
        print(f"{stop[0]} -- backing out and returning home")
        queue.clear()
        seq.request_home()
        t_end = time.time() + 30.0
        while seq.state in ("approach", "dwell", "retreat", "backout") and time.time() < t_end:
            obs = robot.get_observation()
            q = np.radians([obs[f"{name}.pos"] for name in chain.names])
            q_cmd = seq.tick(time.time(), q, None, queue)
            if q_cmd is not None:
                send(q_cmd, grip_cmd)
            time.sleep(1.0 / COLOR_MODE[2])
        move_to_home(robot, home=home, step_deg=args.max_step_deg)
    finally:
        planner.shutdown(wait=False, cancel_futures=True)
        localizer.save()
        pipeline.stop()
        if args.display == "window":
            cv2.destroyAllWindows()
        if trigger is not None:
            trigger.close()
        robot.disconnect()
        for out in (link, streamer, raw_out):
            if out is not None:
                out.close()


def _self_test():
    """Offline: a simulated arm (follows commands at a limited joint rate) touches
    queued points on a noisy tag board 0.30 m in front of it. The board moves 2 cm
    during a transit, disappears briefly, jumps during an approach (the arm must
    back out and retry), a target is moved to the front, and the queue is
    released mid-run. Checks wall clearance every tick and contact accuracy."""
    chain = Chain()
    q_home = np.radians([3.7, 4.0, 94.5, -91.3, -90.8])
    params = ServoParams(dwell_s=0.3, home_after_s=1.0)
    rng = np.random.default_rng(1)
    logs = []
    seq = ContactSequencer(chain, params, q_home, log=logs.append)
    queue = TargetQueue()
    # Tag frame in the base frame: normal toward the robot (-X), tag +Y up.
    R0 = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
    board = {"t": np.array([0.30, 0.0, 0.12]), "visible": True}
    pose_filter = PoseFilter()

    def noisy_frame():
        if not board["visible"]:
            return None
        w = rng.normal(0, np.radians(0.3), 3)
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        return pose_filter.update(_orthonormal((np.eye(3) + K) @ R0), board["t"] + rng.normal(0, 0.0007, 3))

    q = q_home.copy()
    cmd = q.copy()
    dt, now = 1 / 30, 0.0
    contacts, worst_violation, worst_miss = [], 0.0, 0.0
    for ij in [(0, 0), (1, 0), (-1, 1), (0, -1), (1, 1)]:
        queue.toggle(*ij)
    events = {"moved": False, "hidden": False, "jumped": False, "reordered": False, "released": False}

    for k in range(30 * 240):
        now += dt
        # scripted disturbances
        if seq.state == "transit" and seq.target.n == 2 and not events["moved"]:
            board["t"] = board["t"] + np.array([0.0, 0.02, 0.0])
            events["moved"] = True
        if seq.state == "transit" and seq.target.n == 3 and not events["hidden"]:
            board["visible"], events["hidden"], t_hide = False, True, now
        if events["hidden"] and not board["visible"] and now - t_hide > 0.5:
            board["visible"] = True
        if seq.state == "approach" and seq.target.n == 3 and seq.i > 3 and not events["jumped"]:
            board["t"] = board["t"] + np.array([0.0, 0.0, 0.02])
            events["jumped"] = True
        if seq.state == "transit" and seq.target.n == 4 and not events["reordered"]:
            events["reordered"] = queue.select(5)
        if len(contacts) == 4 and not events["released"]:
            events["released"] = queue.clear() or True

        out = seq.tick(now, q, noisy_frame(), queue)
        if out is not None:
            cmd = out
        q = q + np.clip(cmd - q, -np.radians(3), np.radians(3))  # the servos' speed limit
        if seq.model is not None:
            worst_violation = max(worst_violation, seq.model.violation(q))
        if seq.state == "dwell" and (not contacts or contacts[-1][0] is not seq.target or
                                     contacts[-1][1] != seq.t_dwell):
            if np.max(np.abs(q - seq.path[-1])) < 1e-6:
                frame = TagFrame(R0, board["t"])
                goal = frame.point(seq.target.i, seq.target.j, params.spacing_m) \
                    + params.contact_offset_m * frame.normal
                T = chain.fk(q)
                miss = float(np.linalg.norm(T[:3, 3] - goal))
                angle = math.degrees(math.acos(np.clip(T[:3, 2] @ -frame.normal, -1, 1)))
                worst_miss = max(worst_miss, miss)
                contacts.append((seq.target, seq.t_dwell, miss, angle))
        if events["released"] and seq.state == "idle" and seq.at_home:
            break

    for line in logs:
        print("  " + line)
    order = [c[0].n for c in contacts]
    print(f"contacts in order {order}: "
          + ", ".join(f"#{c[0].n} miss {c[2] * 1000:.1f} mm / {c[3]:.1f} deg" for c in contacts))
    print(f"events {events}; worst wall violation {worst_violation * 1000:+.1f} mm; "
          f"ended {seq.describe()} after {now:.0f} s simulated")
    ok = (order == [1, 2, 3, 5] and worst_miss < 0.004 and worst_violation <= 1e-4
          and all(events.values()) and seq.at_home and not queue.items
          and sum("done" in s for s in logs) == 3
          and any("target moved -- backing out" in s for s in logs)
          and any("target moved -- replanning" in s for s in logs))
    print("tag servo self-test:", "ok" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(0 if _self_test() else 1)
    main()
