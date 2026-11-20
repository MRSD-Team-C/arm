"""Visual servoing of the rod arm on the AprilTag board: hold the rod's flat
face --contact-offset (8 mm) off a clicked point, perpendicular to the
surface, and follow it while the board moves.

Target: click a circle (C1-C4) of the target wall (calibration/wall_board.json:
four Tabloid sheets, tools.make_tag_board --wall; so101.board) or any other point of
its plane. The wall's pose comes from all visible tags at their printed
positions, through calibration/tag_robot_calibration.json (camera->base, tag
scale, joint zero offsets in software; collected on the A4 calibration board --
k is the camera's, so it carries over). The target is kept in wall coordinates,
so it moves with the wall, and is still placed while it is out of view, as long
as some of the wall's tags are in it.

Tags (TagWindows): with the board's map and the last pose, each tag's place in
the next frame is predicted, and only small windows around the few tags
nearest the target are searched -- the cost doesn't grow with the board. The
whole frame only after a frame without the board.

Wall: the collision surface is the real wall, re-fit from the D435 depth every
frame (so101.wall_collision.WallTracker): acquired through the board as soon as
it is seen, then tracked, with the arm's own points masked out. Every path
keeps the arm body --clearance from it, and the rod's face --tip-clearance.
The board frame is laid onto it (snap_to_wall): the approach direction is the
wall's normal and the contact point lies on the wall, so the contact is planned
against the plane it is checked against, and one tag's tilt (the other hidden,
by the arm too) moves neither; the tags only place the target within the wall.
This is done where the tags in view are (BoardFrame.pivot), not at the board's
origin: on the wall that can be half a meter away, and a tag tilt of a degree
or two would put it centimeters off the wall there.
Where tags and wall disagree (WALL_AGREE_DEG / WALL_AGREE_M) the board is not
used; for WALL_DISAGREE_FRAMES in a row, the wall is dropped and re-acquired.
The calibration's tag scale should come from the depth (calibrate_tag_robot
--k-from-depth), or the contact lands off the wall the arm touched.

Sequence (one target, followed until released):
  plan        contact pose (IK with wrist_roll pulled to -90 deg) and a wall-safe
              transit, in a worker process: the video keeps going, the arm holds
  transit     to --standoff out along the normal. A target moving more than
              --follow-m / --follow-deg is re-aimed on the move, at most every
              FOLLOW_PERIOD_S: local IK from the planned contact and pre-contact
              poses, the rest straight in joint space (_retarget). Only where that
              fails and it moved more than --replan-m / --replan-deg, or the wall
              comes into the path, the arm stops and replans
  contact     straight in along the normal to --contact-offset, then held there
              while following the target: a move of more than --follow-m /
              --follow-deg is followed, re-aimed at most every FOLLOW_PERIOD_S: one
              IK solve to the new contact pose from the command, straight in joint
              space, wall-checked (a Cartesian line with the rod kept on the normal
              where that fails); a jump of more than --jump-m / --jump-deg backs out along
              the normal and replans. If the board is hidden here (the arm itself
              may cover the tags) the approach finishes onto the last known point.
  lost        board not seen: hold; after --home-after-s back out (if at the wall)
              and go home. The target is kept for --keep-target-s; if the board
              comes back in time tracking resumes.
  unreachable no IK within --max-angle-deg of the normal, or no wall-safe path: the
              arm holds and the target is retried every --retry-s, or as soon as it
              moves -- up to --max-tries failed plans before it is reached. Then it
              is released (home after --home-after-s) and the ground station shows
              "CAN'T PLAN" with the reason for ALERT_S; picking it again starts over.
  release, or another target: back out along the normal first.
While holding (not at home), a wall the board shows coming into the arm's
clearance makes it back away along the wall normal, rod axis kept, once per wall
estimate -- or, where that would turn the rod (near home), step home. Without a wall estimate the arm does not go to the target. With the
board out of view the arm plans against the wall as the board last showed it
(the tracker's estimate may wander onto other surfaces then).

At startup the arm steps to the saved home pose (real.save_home_pose, on the
rod arm; straight in joint space, not wall-aware). There is no start limit
check.

Controls (video window):
  click       follow the circle, or the board point, under the click
  0 / r       release the target: back out, hold, home after --home-after-s
  w           drop the wall estimate and re-acquire it
  h           the drone's HOVER on / off (as the ground station's button; below)
  Esc         back out, step home, quit (SIGTERM, SIGINT and SIGHUP do the same;
              the torque is released on disconnect)

Drone hover (--hover-port, real.wall_hover, real.hover_link): HOVER in the ground
station picks the board tag nearest the image centre; from then on every frame sends
wall_hover where that board point is (whole-board PnP) and the depth wall plane, in the
camera frame, and wall_hover flies PX4 in Offboard to hold the camera --distance-m off
the wall with the point where it was. The arm is not involved and goes on with its own
target. HOVER OFF, the ground station's link dropping, or quitting ends it.

Simulation (sim/run_sim.sh): --camera gz takes the frames from Gazebo, --arm fake moves
a kinematic stand-in instead of the motor bus (real.fake_arm).

Failures: an error in the loop (the camera gone, the motor bus, a bug) is
handled like Esc. A contact plan still running after --plan-timeout-s fails
like any other (its worker is restarted). Where the way home itself fails, the
torque stays on: the arm holds. A crash or a hang of this process is
real.arm_guard's: run under it, this sends it a heartbeat every tick, and it
brings the arm home when they stop.

Remote operation (--remote, real.ground_station), as real.visual_servo: start;
stop (release + home now); release; reset wall; a click on the video picks the
target under it. --mavlink, --video-out and --stream-port as in
real.visual_servo.

Teleop (ground station TELEOP, with its --leader-port; only while started): the
target is released (backing out of a contact first), then the arm follows the
operator's SO-101 leader arm -- at --max-step-deg until within 3 deg of it, then
at up to --teleop-step-deg per tick (real.teleop.TeleopFollower), inside the
chain's limits. No wall avoidance in teleop: steer by the video. Leader -> rod
arm (leader_to_rod): joints 1-4 as they are, B = leader roll + --roll-offset-deg,
rod_tilt = (grip - 50) / 50 * --tilt-range-deg (half-open handle: straight rod).
Teleop copies the leader's roll over B's whole turn (TELEOP_ROLL_DEG, servo 5's
limits; the VS keeps the URDF's -95..+5), tracked continuously from engaging: past
the end stop B holds there until the leader turns back.
AUTO hands back: hold, home after --home-after-s unless a point is clicked (or
back away first if the wall is in the clearance). STOP, the link or the leader
frames dropping for --link-timeout-s, or the RC switch: home now.

Plan log (--plan-log DIR, PlanLog): a JSON line per plan -- time, CPU time, result,
and for contact plans their inputs, which tools/bench_plan.py run --from replays
offline (on the desktop, after a code change).

    conda activate lerobot
    python -m real.rod_servo
    python -m real.rod_servo --remote udp:5005 --video-out raw:5600 --display none
    python -m real.rod_servo --self-test     # offline: simulated arm, board and wall
    python -m real.arm_guard -- <the same arguments>   # home after a crash or a hang too
"""

import argparse
import json
import math
import multiprocessing
import os
import signal

# One BLAS thread, as in the Docker image (Dockerfile): numpy's OpenBLAS threads made the wall fit
# slower and hungrier, and outside the container (the desktop, the simulation) they took 20+ cores and
# starved Gazebo / PX4 SITL. Before numpy is imported; the planner process inherits it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from real.rod_common import CALIB_PATH, PORT, WALL_BOARD_PATH, Calibration, PlanError, count_work, plan_contact
from so101.ik import ik_approach
from so101.wall_collision import ArmCollisionModel, densify, plan_line, plan_to_joints

WIN = "Rod servo"
CLICK_PX = 40
ESCAPE_M = 0.06            # back-off distance when the wall comes into the arm's clearance
ESCAPE_MAX_TURN_DEG = 10.0  # a back-off that turns the rod more is not taken: home instead
SETTLED_AFTER_S = 0.7      # at contact: log where the arm's readings put the rod's face this long after
MAX_TICK_S = 0.1           # _advance: at most this much motion in one tick, however late it is
FOLLOW_PERIOD_S = 0.2      # at contact: re-aim at a moving target at most this often (the arm moves 0.5 deg a tick)
FOLLOW_IK_ITERS = 30       # a follow is one IK solve from the command...
FOLLOW_MAX_JOINT_DEG = 15.0  # ...moving no joint more than this, else a Cartesian line (plan_line)
RETARGET_MAX_JOINT_DEG = 30.0  # transit: a re-aimed contact / pre-contact pose this close to the planned one
ALERT_S = 10.0             # how long the ground station shows "can't plan to ..." after a target is given up
DISAGREE_S = 3.0           # how long the ground station shows the last "disagree:" line
STARTUP_BEAT_S = 90.0      # real.arm_guard: startup (home, camera, planner) may take this long without a heartbeat
SHUTDOWN_BEAT_S = 90.0     # and the way home at the end (30 s of back-out at most, then the steps home)
CONTACT_VIOLATION_M = 0.002  # at contact: back out when the wall comes this far into the clearance
# the board's tags vs the depth wall: farther apart, the board isn't used that frame. Was 15 mm / 10 deg:
# in the 2026-11-10 flight 102 frames were refused, 30 % within 25 mm / 12 deg (the pose filter lagging the
# drone), while single-tag flips are 30-100 deg off. The contact distance comes from the depth wall anyway.
WALL_AGREE_DEG = 12.0
WALL_AGREE_M = 0.025
WALL_DISAGREE_FRAMES = 15  # this many frames in a row: drop the wall estimate and re-acquire it
# Teleop: B = leader wrist roll + this. The leader's roll reads 0 with its trigger's
# axis parallel to wrist_flex's and both rising the same way (Homing_Offset 200,
# 2026-11-02), as B = 0 is defined; seen from the front that pose is the follower's
# B = 0 turned 180 deg, and the arms should look alike.
ROLL_OFFSET_DEG = 180.0
# Teleop: B's reading limit, both ways, 1 deg inside its servo's (0..4094, +-179.96
# deg; tools/write_wrist_ab_calibration). The URDF's -95..+5 (one side, for IK) is
# the VS's.
TELEOP_ROLL_DEG = 179.0


def teleop_limits(chain, off, lo, hi):
    """(reading limits lo, hi deg, model limits lower, upper deg) for teleop: the chain's,
    but B (index 4) over +-TELEOP_ROLL_DEG."""
    lo_d, hi_d = np.degrees(lo), np.degrees(hi)
    lower, upper = np.degrees(chain.lower), np.degrees(chain.upper)
    lo_d[4], hi_d[4] = -TELEOP_ROLL_DEG, TELEOP_ROLL_DEG
    lower[4], upper[4] = lo_d[4] + np.degrees(off[4]), hi_d[4] + np.degrees(off[4])
    return lo_d, hi_d, lower, upper


# ------------------------------------------------------------ targets


@dataclass
class Params:
    contact_offset_m: float = 0.008
    standoff_m: float = 0.05
    clearance_m: float = 0.03
    tip_clearance_m: float = 0.001
    max_angle_deg: float = 8.0
    replan_m: float = 0.02
    replan_deg: float = 5.0
    follow_m: float = 0.005
    follow_deg: float = 1.0
    jump_m: float = 0.05
    jump_deg: float = 10.0
    retry_s: float = 2.0
    max_tries: int = 3
    home_after_s: float = 3.0
    step_rad: float = math.radians(1.0)        # path sample spacing: transits, home, escapes
    line_step_rad: float = math.radians(0.5)   # ... straight lines: approach, contact, back-out
    speed_rad_s: float = math.radians(50.0)    # joint speed along transits, home, escapes
    line_speed_rad_s: float = math.radians(20.0)   # ... along straight lines (into / at the wall); 25 made
    #   following a shaking board at 15 Hz fail more often (simulated: 7 of 8 reached, against 8 of 8)
    max_lag_rad: float = math.radians(10.0)


@dataclass(eq=False)
class Target:
    n: int              # shown on screen and on the ground station's button
    x: np.ndarray       # board frame (as printed), m
    label: str          # "C1" for a circle, "board (x, y) mm" otherwise


@dataclass
class BoardFrame:
    """Board pose in the base frame: x_base = t + k R x_board.

    pivot: the board point (board frame) the tags that gave this pose are around
    (so101.board.tags_center), where the pose is the most accurate: a tilt error moves
    a point by the tilt times its distance from there. Checks against the depth wall
    and the snap onto it are done there, not at the origin."""
    R: np.ndarray
    t: np.ndarray
    k: float = 1.0
    pivot: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def point(self, x):
        return self.t + self.k * (self.R @ np.asarray(x, dtype=float))

    @property
    def normal(self):
        """Out of the printed face, toward the camera and the arm."""
        return self.R[:, 2]

    @property
    def anchor(self):
        """The pivot in the base frame."""
        return self.point(self.pivot)


def _angle_deg(a, b):
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


def snap_to_wall(frame, wall, cam):
    """The board frame laid onto the depth wall, or None where the two disagree by more
    than WALL_AGREE_DEG / WALL_AGREE_M (at the frame's pivot).

    Its normal is turned onto the wall's and its pivot -- where the tags in view are --
    moved along the camera ray (from cam, the camera's position in the base frame) onto
    the wall. The wall is a fit to thousands of depth points and the arm's clearance is
    checked against it, so the contact pose is planned against the same plane; the tags
    only place the target within it, and a single tag's tilt doesn't move the target.
    Done at the origin instead, a tilt error would move the target by the tilt times the
    origin's distance from the tags along the ray: on the 2 x 2 wall, 2 deg and 0.6 m
    put it ~3 cm off (and the origin 2 cm off the wall, failing the check)."""
    a, b = frame.normal, wall.n
    p = frame.anchor
    if _angle_deg(a, b) > WALL_AGREE_DEG or abs(wall.distance(p)) > WALL_AGREE_M:
        return None
    v, c = np.cross(a, b), float(a @ b)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    turn = np.eye(3) + vx + vx @ vx / (1.0 + c)     # a onto b
    ray = p - cam
    if abs(float(b @ ray)) < 1e-6:
        return None
    s = float(b @ (wall.p0 - cam)) / float(b @ ray)
    R = turn @ frame.R
    return BoardFrame(R, cam + s * ray - frame.k * (R @ frame.pivot), frame.k, frame.pivot)


# ------------------------------------------------------------ planning


def plan_job(model, q, point, n, params, count=False):
    """Contact plan, self-contained for the planner process: (plan, None, stats) or
    (None, why, stats). stats: plan_s and cpu_s (this thread's CPU time) of the plan
    itself, and with count its work (rod_common.count_work), else None."""
    t, c = time.perf_counter(), time.thread_time()
    with count_work() if count else nullcontext() as counts:
        try:
            plan, why = plan_contact(model.chain, model, q, point, n, params.contact_offset_m, params.standoff_m,
                                     params.max_angle_deg), None
        except PlanError as e:
            plan, why = None, str(e)
    return plan, why, dict(plan_s=time.perf_counter() - t, cpu_s=time.thread_time() - c, counts=counts)


def leader_to_rod(q_leader, lo_deg, hi_deg, tilt_range_deg, roll_offset_deg=ROLL_OFFSET_DEG, roll=None):
    """Rod-arm servo readings (deg, chain order) for a leader frame (deg; gripper 0-100),
    and the leader's roll as B, unwrapped (pass it back as `roll` next time).

    The leader is unchanged, so its angles are the old gripper arm's: joints 1-4 as
    they are; B = roll + roll_offset_deg, A = (grip - 50) / 50 * tilt_range_deg, so a
    half-open handle keeps the rod straight (tilt_range_deg 0 holds A at 0). The roll
    is unwrapped from the previous call's (none: in -180..180), so B never jumps round;
    past lo_deg[4]..hi_deg[4] it holds at the limit until the leader turns back."""
    q = np.array(q_leader[:5], dtype=float)
    b = (q[4] + roll_offset_deg + 180.0) % 360.0 - 180.0
    if roll is not None:
        b = roll + (b - roll + 180.0) % 360.0 - 180.0
    q[4] = np.clip(b, lo_deg[4], hi_deg[4])
    return np.append(q, (q_leader[5] - 50.0) / 50.0 * tilt_range_deg), b


class InlinePlanner:
    """Plans right away in this process (the self-test); main() uses a worker process."""

    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future

    def cancel(self):
        pass

    def shutdown(self, **_):
        pass


class PlanCancelled(Exception):
    """A plan dropped while it was queued or running (WorkerPlanner.cancel)."""


# In the planner process: the generation the main process wants (a shared Value, from
# _planner_init), and the one of the job running now (None between jobs).
_PLAN_GEN, _PLAN_RUNNING = None, None


def _planner_init(gen):
    global _PLAN_GEN
    _PLAN_GEN = gen
    signal.signal(signal.SIGUSR1, _planner_cancel_signal)


def _planner_cancel_signal(signum, frame):
    # Only inside a job that is no longer wanted: between jobs the worker is waiting on its
    # queue, and an exception there would kill it. Raised here, it leaves the job (whatever
    # it is computing) and the executor hands it to that job's future; the worker goes on.
    if _PLAN_RUNNING is not None and _PLAN_GEN.value != _PLAN_RUNNING:
        raise PlanCancelled()


def _planner_job(gen, fn, *args):
    global _PLAN_RUNNING
    if _PLAN_GEN.value != gen:   # dropped while it waited in the queue: not even started
        raise PlanCancelled()
    _PLAN_RUNNING = gen
    try:
        return fn(*args)
    finally:
        _PLAN_RUNNING = None


class WorkerPlanner:
    """Plans in one worker process (the video keeps going meanwhile), one plan at a time and
    only the latest: submit() and cancel() drop the plan before it at once -- a queued one
    never starts, a running one is interrupted (SIGUSR1 to the worker) -- so a new target
    never waits behind plans for old ones."""

    def __init__(self, warm=True):
        ctx = multiprocessing.get_context("spawn")
        self.gen = ctx.Value("i", 0)
        self.pool = ProcessPoolExecutor(max_workers=1, mp_context=ctx, initializer=_planner_init,
                                        initargs=(self.gen,))
        self.future = None
        if warm:   # the imports now, so the first click doesn't also wait for them
            self.pool.submit(math.sqrt, 0.0).result()

    def submit(self, fn, *args):
        self.cancel()
        self.future = self.pool.submit(_planner_job, self.gen.value, fn, *args)
        return self.future

    def cancel(self):
        """Drop the plan submitted last, if it is not done yet."""
        with self.gen.get_lock():
            self.gen.value += 1
        if self.future is not None and not self.future.done() and not self.future.cancel():
            for proc in list(self.pool._processes.values()):
                try:
                    os.kill(proc.pid, signal.SIGUSR1)
                except OSError:
                    pass
        self.future = None

    def kill(self):
        """A hung worker: terminate it, so its plan fails (BrokenProcessPool) like any other."""
        for proc in list(self.pool._processes.values()):
            proc.terminate()
        self.shutdown(wait=False, cancel_futures=True)

    def shutdown(self, **kw):
        self.pool.shutdown(**kw)


class RodSequencer:
    """Goes to the selected target and follows it; no hardware, so it can be tested offline.

    tick(now, q, frame, wall, target) every frame, with the measured joints (model
    angles), the board (BoardFrame, None while it is not seen), the wall (Wall,
    None without an estimate) and the selected Target (None: released). Returns the
    joint command (model angles); holding repeats the last one.

    States: idle (home or holding), planning, transit, contact (the straight line
    in, then following), backout, home.
    """

    def __init__(self, chain, params, q_home=None, planner=None, log=print, plan_log=None, count_work=False):
        self.chain, self.p, self.q_home = chain, params, q_home
        self.planner = planner if planner is not None else InlinePlanner()
        self.log = log
        self.plan_log = plan_log    # called with a dict per finished plan (PlanLog), or None
        self.count_work = count_work  # contact plans also count their work, for the plan log
        self.state = "idle"
        self.path, self.i = None, 0
        self.cmd = None
        self.target = None          # being worked on (planning .. contact)
        self.point = self.n = None  # surface point and normal of the current transit / contact
        self.q_contact = self.q_pre = None  # the transit's contact and pre-contact poses (retarget seeds)
        self.pending = None         # (future, target, point, n, model)
        self.model = None           # ArmCollisionModel of the current wall
        self._escaped = None        # the wall last backed away from (escape: once per wall estimate)
        self.at_home = True
        self.last_active = None
        self.lost_since = None
        self.failure = None         # (target, why, time, point): the last failed plan
        self.tries, self.tries_target = 0, None  # failed plans for tries_target since picked or last reached
        self.gave_up = None         # (target, why): no more tries after max_tries failures
        self.after = "idle"         # where a back-out ends: "idle" or "home"
        self.go_home = False
        self.reached = False
        self.angle_deg = None       # rod axis off the normal, planned
        self.plan_s = []            # how long finished plans took (s), for --perf-s; the caller clears it
        self._t_plan = None
        self._t_follow = -math.inf  # last follow plan (at most one per FOLLOW_PERIOD_S)
        self._settle_at = None      # when to log how the contact settled (_log_settled)
        self._t_tick, self._dt = None, 0.0   # last tick, and the time since the one before (_advance)
        self._replan_i = 1          # a replan on the move: the path index (self.i) it starts at
        self._speed, self._step, self._due, self._corners = 0.0, 1.0, 0.0, set()
        self._warned = set()

    # --- helpers

    def request_home(self):
        self.go_home = True

    def take_over(self, q_cmd, now):
        """Teleop is driving the arm (to q_cmd, model angles): no target, plan or path.
        Handed back, the arm holds there, then goes home after --home-after-s -- as
        after a release -- or first backs away if the wall is in its clearance."""
        if self.pending is not None:
            self.planner.cancel()
        self.state, self.path, self.target, self.pending = "idle", None, None, None
        self.point = self.n = None
        self.cmd = np.array(q_cmd, dtype=float)
        self.at_home, self.go_home, self.reached, self.failure = False, False, False, None
        self.tries, self.tries_target, self.gave_up = 0, None, None
        self.last_active = now

    def _warn_once(self, key, text):
        if key not in self._warned:
            self._warned.add(key)
            self.log(text)

    def _set_wall(self, wall):
        if wall is None:
            changed, self.model = self.model is not None, None
            return changed
        if self.model is not None and self.model.wall is wall:
            return False
        self.model = ArmCollisionModel(self.chain, wall, clearance=self.p.clearance_m,
                                       tip_clearance=self.p.tip_clearance_m)
        return True

    def _inline(self, kind, fn, *args, **kw):
        """fn(*args, **kw), a plan in this process (it holds up the loop), timed for the plan log."""
        if self.plan_log is None:
            return fn(*args, **kw)
        t, c = time.perf_counter(), time.thread_time()
        out = fn(*args, **kw)
        self.plan_log(dict(kind=kind, ok=out is not None, plan_s=time.perf_counter() - t,
                           cpu_s=time.thread_time() - c))
        return out

    def _start(self, state, waypoints, step):
        """Follow waypoints from here, sampled every `step` (rad): at speed_rad_s, or
        line_speed_rad_s with line_step_rad (the straight lines into and at the wall)."""
        path, corners = [np.asarray(waypoints[0], dtype=float)], set()
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            path += densify([a, b], step)[1:]
            corners.add(len(path))   # 1-based index (self.i) of each waypoint
        self.state, self.path, self.i, self._corners = state, path, 1, corners
        self._speed = self.p.line_speed_rad_s if step == self.p.line_step_rad else self.p.speed_rad_s
        self._step, self._due = step, 0.0

    def _advance(self, q):
        """Next command along the path (all joints together) at the path's speed, by the time
        since the last tick -- not a sample a tick, so a slow loop doesn't slow the arm; waiting
        while the arm lags. A tick never skips a waypoint (a corner of the path): the command
        stays on the polyline that was checked against the wall."""
        if self.i < len(self.path) and np.max(np.abs(q - self.path[self.i - 1])) <= self.p.max_lag_rad:
            self._due += self._speed * self._dt / self._step   # samples due by now
            k = int(self._due + 1e-9)   # 0.9999... is a whole sample
            self._due -= k
            end = min(self.i + k, len(self.path))
            end = min([c for c in self._corners if self.i < c <= end], default=end)
            self.i = end
        else:
            self._due = 0.0   # lagging: no catching up afterwards
        self.cmd = self.path[min(self.i, len(self.path)) - 1]
        return self.cmd

    @property
    def _done(self):
        return self.path is not None and self.i >= len(self.path)

    def _fail(self, now, target, why, point):
        """A failed plan for target: hold, and try again later -- up to max_tries times before
        it is reached, then give up on it (gave_up; the caller releases it)."""
        self.failure = (target, why, now, point)
        self.tries += 1
        if self.tries >= self.p.max_tries:
            self.gave_up = (target, why)
            self.log(f"#{target.n} {target.label}: {why} -- no plan after {self.tries} tries, giving up")
        else:
            self.log(f"#{target.n} {target.label}: {why} -- holding; try {self.tries} of {self.p.max_tries}, "
                     f"again in {self.p.retry_s:g} s or when it moves")

    def _may_try(self, now, target, frame, timed):
        """Plan for target now? Not once given up on, nor right after a failure on it unless it
        moved (or, timed, --retry-s passed)."""
        if self.gave_up is not None and self.gave_up[0] is target:
            return False
        if self.failure is None or self.failure[0] is not target:
            return True
        _, _, t, point = self.failure
        moved = np.linalg.norm(frame.point(target.x) - point) > self.p.replan_m
        return moved or (timed and now - t >= self.p.retry_s)

    def _request(self, now, q, target, frame, moving=False):
        """Ask the planner for a contact plan to target. The arm holds ("planning") until it
        comes -- or, moving, the transit goes on meanwhile (a replan on the move: the plan is
        made from the command now, and _splice joins it from wherever the arm is by then)."""
        point, n = frame.point(target.x), frame.normal
        start = self.cmd.copy() if moving else q.copy()
        future = self.planner.submit(plan_job, self.model, start, point, n, self.p, self.count_work)
        self.pending, self._t_plan = (future, target, point, n, self.model, start), now
        if moving:
            self._replan_i = self.i   # where on the path the plan starts
            return None
        self.state, self.path, self.target = "planning", None, target
        return self._poll(now, q)

    def _drop_plan(self):
        """A plan asked for and not needed any more: not computed any further."""
        if self.pending is not None:
            self.planner.cancel()
            self.pending = None

    def _poll(self, now, q):
        if not self.pending[0].done():
            return self.cmd
        return self._take_plan(now, q)

    def _splice(self, transit):
        """From the command onto a plan made from where the arm was when it was asked for
        (transit[0]) -- the arm went on along its path meanwhile: straight onto the latest of
        the plan's waypoints the wall allows, else back the way it came, then the plan.
        Checked on the current wall; None if neither is clear."""
        for k in range(len(transit) - 1, 0, -1):
            way = [self.cmd] + [np.asarray(w, dtype=float) for w in transit[k:]]
            if self.model.check_path(way):
                return way
        way = [self.cmd] + self.path[self._replan_i - 1:self.i - 1][::-1] + [np.asarray(w, dtype=float)
                                                                            for w in transit]
        return way if self.model.check_path(way) else None

    def _take_plan(self, now, q, moving=False):
        """The finished plan: start its transit (moving: joined from where the arm is now), or
        hold after a failure."""
        future, target, point, n, model, q_start = self.pending
        self.plan_s.append(now - self._t_plan)
        self.pending = None
        if not moving:
            self.state, self.target = "idle", None
        try:
            plan, why, stats = future.result()
        except Exception as e:   # the planner process died: like a failed plan
            plan, why, stats = None, f"planner error: {e!r}", {}
        way = None
        if plan is not None and moving:
            way = self._splice(plan["transit"]) if self.model is not None else None
            if way is None:
                plan, why = None, "the wall moved while planning (no clear way onto the new plan)"
        elif plan is not None:
            if self.model is not model and (self.model is None or not self.model.check_path([q] + plan["transit"])):
                plan, why = None, "the wall moved while planning"
            way = plan["transit"] if plan is not None else None
        if self.plan_log is not None:
            # With the inputs, so tools/bench_plan.py can replay it.
            self.plan_log(dict(kind="contact", ok=plan is not None,
                               result=plan["kind"] if plan is not None else why, target=target.label,
                               n=target.n, latency_s=now - self._t_plan, moving=moving, **stats,
                               angle_deg=plan["angle_deg"] if plan is not None else None,
                               q_start=q_start.tolist(), point=point.tolist(), normal=n.tolist(),
                               wall_n=model.wall.n.tolist(), wall_p0=model.wall.p0.tolist()))
        if plan is None:
            self._fail(now, target, why, point)
            if moving:   # the transit was aimed at where the target was: hold here
                self.state, self.path, self.target = "idle", None, None
            return self.cmd
        self.failure = None
        self.target, self.point, self.n, self.angle_deg = target, point, n, plan["angle_deg"]
        self.q_contact, self.q_pre = plan["q_contact"], plan["q_pre"]
        self._start("transit", way, self.p.step_rad)
        self.at_home, self.last_active = False, now
        self.log(f"#{target.n} {target.label}: {plan['kind']} transit, rod {plan['angle_deg']:.1f} deg off "
                 f"the normal, standoff {plan['standoff_m'] * 100:.1f} cm" + (", joined on the move" if moving else ""))
        return self._advance(q)

    def _plan_home(self, q):
        if self.q_home is None:
            self._warn_once("nohome", "no home pose -- holding instead")
            return False
        plan = (self._inline("home", plan_to_joints, self.chain, self.model, q, self.q_home) if self.model is not None
                else dict(waypoints=[q, self.q_home], kind="direct (no wall)"))
        # Only straight in joint space: a detour's retreat pose is position-only IK, which on
        # this arm can swing the rod around into the arm itself (no self-collision model).
        if plan is None or not plan["kind"].startswith("direct"):
            self.log("no direct wall-safe path home -- holding")
            return False
        self._start("home", plan["waypoints"], self.p.step_rad)
        self.log("returning home")
        return True

    def _log_settled(self, target, q):
        """Once per contact, after SETTLED_AFTER_S: where the measured arm put the rod's face
        (FK of the readings), against the plan -- sag under gravity and calibration error
        along the normal, which the planned offset has to cover."""
        self._settle_at = None
        T = self.chain.fk(q)
        gap = float(self.model.wall.distance(T[:3, 3]))
        lag = np.degrees(self.cmd - q)
        self.log(f"#{target.n}: settled -- face {gap * 1e3:.1f} mm off the wall by the joint readings "
                 f"(planned {self.p.contact_offset_m * 1e3:.0f}), axis {_angle_deg(T[:3, 2], -self.n):.1f} deg off "
                 f"the normal; command - reading deg {np.round(lag, 1).tolist()}")
        if self.plan_log is not None:
            self.plan_log(dict(kind="settled", target=target.label, n=target.n, gap_m=gap,
                               planned_m=self.p.contact_offset_m, lag_deg=lag.round(2).tolist(),
                               q=q.tolist(), cmd=self.cmd.tolist(), normal=self.n.tolist()))

    def _retarget(self, point, n):
        """The transit onto a moved target without a fresh plan: the contact and the
        pre-contact pose solved again by local IK from the planned ones (no branch flips:
        no joint more than RETARGET_MAX_JOINT_DEG), then from the command straight to the
        new pre-contact pose in joint space, wall-checked. Waypoints, or None.

        Accepted as plan_contact accepts a plan: the rod within --max-angle-deg of the
        normal at the contact only. The pre-contact pose may aim worse (plan_contact's
        comes off a line back out, unchecked; near the joint limits 7-16 deg is common):
        held to 5 deg there too, these re-aims failed on 28 of 28 replans logged live."""
        if self.q_contact is None:
            return None
        poses = []
        for q0, d, aimed in ((self.q_contact, self.p.contact_offset_m, True), (self.q_pre, self.p.standoff_m, False)):
            q, ok, _, angle = ik_approach(self.chain, point + d * n, -n, q0=q0, restarts=1, pose_seed=False,
                                          max_iters=FOLLOW_IK_ITERS)
            if (not ok or (aimed and math.degrees(angle) > self.p.max_angle_deg)
                    or np.max(np.abs(q - q0)) > math.radians(RETARGET_MAX_JOINT_DEG)):
                return None
            poses.append((q, angle))
        (q_c, angle), (q_pre, _) = poses
        if self.model.violation(q_c) > 0 or not self.model.check_path([self.cmd, q_pre]):
            return None
        self.q_contact, self.q_pre, self.angle_deg = q_c, q_pre, math.degrees(angle)
        return [self.cmd, q_pre]

    def _follow_path(self, point, n):
        """From the command to the contact pose on the moved target: one IK solve seeded
        from the command, then straight in joint space (the move is a few mm along the
        wall), wall-checked; plan_line's Cartesian line where that doesn't do."""
        goal = point + self.p.contact_offset_m * n
        q, ok, _, angle = ik_approach(self.chain, goal, -n, q0=self.cmd, restarts=1, pose_seed=False,
                                      max_iters=FOLLOW_IK_ITERS)
        if (ok and math.degrees(angle) <= self.p.max_angle_deg
                and np.max(np.abs(q - self.cmd)) <= math.radians(FOLLOW_MAX_JOINT_DEG)
                and self.model.check_path([self.cmd, q])):
            return dict(waypoints=[self.cmd, q], angle_deg=math.degrees(angle))
        return plan_line(self.chain, self.model, self.cmd, goal, -n)

    def _back_out(self, after, why):
        """Straight out along the current normal, from the command, to about --standoff."""
        q0, n = self.cmd, self.n
        line = None
        if n is not None:
            tip = self.chain.fk(q0)[:3, 3]
            out = max(0.01, self.p.standoff_m - self.p.contact_offset_m)
            line = self._inline("backout", plan_line, self.chain, self.model, q0, tip + out * n, -n, min_length=0.005)
        if line is not None:
            wps = line["waypoints"]
        elif self.path is not None and self.state == "contact":
            wps = self.path[:min(self.i, len(self.path))][::-1]   # back the way the line came
        else:
            wps = [q0]
        self.log(f"{why} -- backing out")
        self._start("backout", wps, self.p.line_step_rad)
        self.after = after

    def describe(self):
        if self.state == "idle":
            text = "home" if self.at_home else "hold"
        elif self.target is not None and self.state != "home":
            text = f"{self.state} #{self.target.n}" + (" (at contact)" if self.state == "contact" and self.reached else
                                                       " (replanning)" if self.state == "transit" and self.pending
                                                       else "")
        else:
            text = self.state
        if self.failure is not None:
            text += f"  [#{self.failure[0].n}: {self.failure[1]}]"
        return text

    # --- control

    def tick(self, now, q, frame, wall, target):
        q = np.asarray(q, dtype=float)
        if self.cmd is None:
            self.cmd, self.last_active = q.copy(), now
        # the time since the last tick, for _advance; at most MAX_TICK_S of motion in one tick
        self._dt = 0.0 if self._t_tick is None else min(max(now - self._t_tick, 0.0), MAX_TICK_S)
        self._t_tick = now
        wall_changed = self._set_wall(wall)
        seen = frame is not None
        if seen:
            self.lost_since = None
        elif self.lost_since is None:
            self.lost_since = now
        lost_long = not seen and now - self.lost_since > self.p.home_after_s
        if self.failure is not None and self.failure[0] is not target:
            self.failure = None
        if target is not self.tries_target:   # picked (or released): count its failures from 0
            self.tries, self.tries_target = 0, target
            if self.gave_up is not None and self.gave_up[0] is not target:
                self.gave_up = None
        st = self.state

        if st == "planning":
            if self.go_home or target is not self.pending[1] or self.model is None:
                self.planner.cancel()   # not computed any further
                self.pending, self.state, self.target = None, "idle", None   # the result is dropped
                st = "idle"
            else:
                return self._poll(now, q)

        if st == "transit":
            if self.go_home or target is not self.target:
                self._drop_plan()
                self.state, self.path, self.target = "idle", None, None
                st = "idle"    # home, or plan to the new target from here
            elif not seen or self.model is None:
                if lost_long:
                    self._drop_plan()
                    self.log(f"#{self.target.n}: board lost -- going home, target kept")
                    self.state, self.path, self.target, self.go_home = "idle", None, None, True
                    st = "idle"
                else:
                    return self.cmd   # hold until it is back (a replan going on is kept)
            elif self.pending is not None and self.pending[0].done():   # the replan on the move is back
                return self._take_plan(now, q, moving=True)
            else:
                point, n = frame.point(target.x), frame.normal
                unsafe = wall_changed and not self.model.check_path([q] + self.path[self.i:])
                dp, dn = np.linalg.norm(point - self.point), _angle_deg(n, self.n)
                if unsafe or ((dp > self.p.follow_m or dn > self.p.follow_deg)
                              and now - self._t_follow >= FOLLOW_PERIOD_S):
                    # Re-aim on the move, as at contact: local IK from the planned poses, the
                    # rest of the way straight in joint space. Where that fails and the target
                    # moved far enough to matter, a fresh plan in the worker -- on the move: the
                    # arm goes on meanwhile. It stops only where the rest of its path is no
                    # longer clear of the wall.
                    self._t_follow = now
                    path = self._inline("retarget", self._retarget, point, n)
                    if path is not None:
                        self._drop_plan()   # re-aimed after all: the replan is not needed
                        self.point, self.n = point, n
                        self._start("transit", path, self.p.step_rad)
                    elif unsafe:
                        self.log(f"#{target.n}: wall moved into the path -- stopping to replan")
                        return self._request(now, q, target, frame)
                    elif self.pending is None and (dp > self.p.replan_m or dn > self.p.replan_deg):
                        self.log(f"#{target.n}: target moved -- replanning on the move")
                        self._request(now, q, target, frame, moving=True)
                cmd = self._advance(q)
                self.last_active = now
                if self._done:
                    # Straight in onto the latest point, from the commanded pre-contact pose.
                    line = self._inline("approach", plan_line, self.chain, self.model, self.path[-1],
                                        point + self.p.contact_offset_m * n, -n)
                    if line is None:
                        if self.pending is not None:
                            return cmd   # at the old pre-contact pose: wait there for the replan
                        self._fail(now, target, "no straight approach from here", point)
                        self.state, self.path, self.target = "idle", None, None
                        return cmd
                    self._drop_plan()   # in from here after all
                    self.point, self.n, self.angle_deg, self.reached = point, n, line["angle_deg"], False
                    self._start("contact", line["waypoints"], self.p.line_step_rad)
                return cmd

        if st == "contact":
            if self.go_home or target is not self.target:
                self._back_out("home" if self.go_home else "idle",
                               "going home" if self.go_home else "target released or changed")
                self.go_home = False
                return self._advance(q)
            if lost_long:
                self._back_out("home", f"#{target.n}: board lost")
                return self._advance(q)
            if seen and self.model is not None:
                point, n = frame.point(target.x), frame.normal
                dp, dn = np.linalg.norm(point - self.point), _angle_deg(n, self.n)
                if dp > self.p.jump_m or dn > self.p.jump_deg:
                    self._back_out("idle", f"#{target.n}: target jumped {dp * 1e3:.0f} mm / {dn:.0f} deg")
                    return self._advance(q)
                if self.model.violation(self.cmd) > CONTACT_VIOLATION_M:
                    self._back_out("idle", f"#{target.n}: the wall came into the arm's clearance")
                    return self._advance(q)
                if (dp > self.p.follow_m or dn > self.p.follow_deg) and now - self._t_follow >= FOLLOW_PERIOD_S:
                    self._t_follow = now
                    line = self._inline("follow", self._follow_path, point, n)
                    if line is None:
                        self._back_out("idle", f"#{target.n}: can't follow along the wall from here")
                        return self._advance(q)
                    self.point, self.n, self.angle_deg = point, n, line["angle_deg"]
                    self._start("contact", line["waypoints"], self.p.line_step_rad)
            # board hidden (maybe by the arm itself): finish onto the last known point
            cmd = self._advance(q)
            self.last_active = now
            if self._done and not self.reached:
                self.reached, self.tries = True, 0
                self._settle_at = now + SETTLED_AFTER_S
                self.log(f"#{target.n}: at contact, {self.p.contact_offset_m * 1e3:.0f} mm off the surface")
            elif self.reached and self._settle_at is not None and now >= self._settle_at and self.model is not None:
                self._log_settled(target, q)
            return cmd

        if st == "backout":
            cmd = self._advance(q)
            if self._done:
                self.state, self.path, self.target, self.point = "idle", None, None, None
                self.go_home = self.go_home or self.after == "home"
                self.last_active = now
            return cmd

        if st == "home":
            if (target is not None and seen and self.model is not None and not self.go_home
                    and self._may_try(now, target, frame, timed=False)):
                self.state, self.path = "idle", None   # a new target: plan from here
                st = "idle"
            else:
                self.go_home = False
                cmd = self._advance(q)
                if self._done:
                    self.log("at home pose")
                    self.state, self.path, self.at_home = "idle", None, True
                return cmd

        # idle: home, or holding
        if self.go_home:
            self.go_home = False
            if not self.at_home and self._plan_home(q):
                return self._advance(q)
            return self.cmd
        if target is not None and seen and self.model is not None and self._may_try(now, target, frame, timed=True):
            return self._request(now, q, target, frame)
        # A wall in the clearance: only one the board shows now (seen), once per wall estimate
        # (never chase one that follows the arm), and not at home, the pose that is safe by
        # definition. Straight back with the rod's axis kept where the arm can (from a contact,
        # say); near home it can't -- wrist_flex is on its limit, and the line swings rod_tilt
        # by ~80 deg, into the arm itself -- so it steps home instead (joint space, wall-checked).
        if (seen and not self.at_home and self.model is not None and self.model.wall is not self._escaped
                and self.model.violation(q) > 0):
            self._escaped = self.model.wall
            T = self.chain.fk(q)
            line = self._inline("escape", plan_line, self.chain, self.model, q,
                                T[:3, 3] + ESCAPE_M * self.model.wall.n, T[:3, 2], min_length=0.01)
            if line is not None and _angle_deg(self.chain.fk(line["q_goal"])[:3, 2], T[:3, 2]) <= ESCAPE_MAX_TURN_DEG:
                self.log("the wall came into the arm's clearance -- backing away")
                self._start("backout", line["waypoints"], self.p.step_rad)
                self.after = "idle"
                return self._advance(q)
            self.log("the wall came into the arm's clearance, no straight way back from here")
            if self._plan_home(q):
                return self._advance(q)
        if not self.at_home and now - self.last_active > self.p.home_after_s:
            self.last_active = now   # retry after another --home-after-s if this fails
            if self._plan_home(q):
                return self._advance(q)
        return self.cmd


# ------------------------------------------------------------ main


def pick_target(u, v, n, pose, board, circle_uv, intr):
    """Target under pixel (u, v): the nearest circle within CLICK_PX, else the board-plane point. Or a message."""
    import pyrealsense2 as rs

    if pose is None:
        return "board not visible"
    if circle_uv is not None:
        d = np.linalg.norm(circle_uv - [u, v], axis=1)
        d[~np.isfinite(d)] = np.inf
        k = int(np.argmin(d))
        if d[k] < CLICK_PX:
            c = board["circles"][k]
            return Target(n, np.array(c["xyz_m"], dtype=float), c["name"])
    R_n, t_n = pose
    ray = np.array(rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], 1.0))
    denom = R_n[:, 2] @ ray
    if abs(denom) < 1e-6:
        return "click is along the board plane"
    s = (R_n[:, 2] @ t_n) / denom
    if s <= 0:
        return "click is behind the camera"
    x = R_n.T @ (s * ray - t_n)
    x[2] = 0.0
    return Target(n, x, f"board ({x[0] * 1e3:+.0f}, {x[1] * 1e3:+.0f}) mm")


def draw_overlay(img, intr, calib, chain, q, dets, corners, pose, board, circle_uv, target, seq, wall,
                 frame, tag_frame, facing_away, fps, local, windows=()):
    """frame: the board on the depth wall (what the arm uses); tag_frame: from the tags alone;
    windows: where the tags were searched (TagWindows), drawn on the local view only."""
    from so101.apriltag_grid import project_points

    def text(s, y, color):
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    for d in dets:
        cv2.polylines(img, [np.round(d.corners).astype(np.int32)], True,
                      (0, 255, 0) if d.id in corners else (0, 140, 255), 2, cv2.LINE_AA)
    if circle_uv is not None:
        for p in circle_uv:
            if np.all(np.isfinite(p)):
                cv2.circle(img, tuple(np.round(p).astype(int)), 9, (255, 200, 0), 1, cv2.LINE_AA)
    if target is not None and pose is not None:
        R_n, t_n = pose
        uv = project_points(intr, R_n @ target.x + t_n)[0]
        if np.all(np.isfinite(uv)):
            c = (0, 255, 0) if seq.state == "contact" and seq.reached else (255, 0, 255)
            cv2.circle(img, tuple(np.round(uv).astype(int)), 16, c, 3, cv2.LINE_AA)
            cv2.putText(img, f"#{target.n}", tuple(np.round(uv + [18, -18]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    T = chain.fk(q)
    uv = project_points(intr, calib.to_cam(np.array([T[:3, 3] - calib.L * T[:3, 2], T[:3, 3]])))
    if np.all(np.isfinite(uv)):
        a, b = np.round(uv).astype(int)
        cv2.line(img, tuple(a), tuple(b), (0, 255, 0), 3, cv2.LINE_AA)
        cv2.circle(img, tuple(b), 5, (0, 255, 0), -1, cv2.LINE_AA)
    if not local:
        return
    for x0, y0, x1, y1 in windows:
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (160, 160, 160), 1)
    lines = [(f"arm: {seq.describe()}", (255, 0, 255))]
    if target is not None:
        s = f"target #{target.n} {target.label}"
        if frame is not None:
            p = frame.point(target.x)
            d = frame.R.T @ (T[:3, 3] - p)
            s += (f"   model face: {d[2] * 1e3:+.1f} mm off the surface, {np.hypot(d[0], d[1]) * 1e3:.1f} mm "
                  f"to the side, axis {_angle_deg(T[:3, 2], -frame.normal):.1f} deg")
        lines.append((s, (255, 255, 255)))
    if wall is None:
        lines.append(("wall: none (acquired through the board)", (0, 140, 255)))
    else:
        s = f"wall: n {wall.n.round(2)}"
        if tag_frame is not None:
            tilt = math.degrees(math.acos(min(1.0, abs(float(wall.n @ tag_frame.normal)))))
            s += f"   tags vs depth wall: {wall.distance(tag_frame.anchor) * 1e3:+.1f} mm, {tilt:.1f} deg"
            if frame is None:
                s += " -- disagree, board not used"
        lines.append((s, (0, 255, 255)))
    if facing_away:
        lines.append(("the board faces away from the arm -- not used", (0, 0, 255)))
    lines.append((f"tags {sorted(d.id for d in dets)}   {fps:4.1f} fps", (200, 200, 200)))
    for n, (s, c) in enumerate(lines):
        text(s, 25 + 24 * n, c)


def draw_hover(img, intr, hover, now):
    """The drone's hover reference on the video: a cyan cross where the reference tag's centre was
    at the click (where the drone holds it), a circle where it is now, and a line with the state."""
    from so101.apriltag_grid import project_points

    if hover is None or hover.ref is None or not hover.engage or hover.ref["cam"] is None:
        return
    ref_uv = project_points(intr, hover.ref["cam"])[0]
    cyan = (255, 255, 0)
    if np.all(np.isfinite(ref_uv)):
        c = tuple(np.round(ref_uv).astype(int))
        cv2.drawMarker(img, c, cyan, cv2.MARKER_CROSS, 40, 2, cv2.LINE_AA)
        if hover.tag_cam is not None:
            uv = project_points(intr, hover.tag_cam)[0]
            if np.all(np.isfinite(uv)):
                p = tuple(np.round(uv).astype(int))
                cv2.circle(img, p, 12, cyan, 2, cv2.LINE_AA)
                cv2.line(img, c, p, cyan, 1, cv2.LINE_AA)
    st = hover.describe(now)
    s = f"HOVER tag #{st['tag']}: " + (f"{st.get('state')} (PX4 {st.get('px4')})" if st["controller"]
                                       else "no answer from wall_hover")
    if st.get("d") is not None:
        s += f"  d {st['d']:.3f} -> {st['d_ref']:.3f} m" if st.get("d_ref") is not None else f"  d {st['d']:.3f} m"
    y = img.shape[0] - 20
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cyan, 2, cv2.LINE_AA)


class Perf:
    """Loop rate, mean ms per stage (lap() after each) and plan times, printed every
    every_s -- to see what the loop costs next to other loads on the Jetson."""

    def __init__(self, every_s):
        self.every_s, self.t0, self.n, self.ms, self.t = every_s, time.time(), 0, {}, None
        self.notes = {}

    def note(self, key, value):
        """A value averaged over the period and printed after the stages (e.g. the image's gray)."""
        acc = self.notes.setdefault(key, [0.0, 0])
        acc[0] += value
        acc[1] += 1

    def lap(self, stage=None):
        t = time.perf_counter()
        if stage is not None:
            self.ms[stage] = self.ms.get(stage, 0.0) + (t - self.t) * 1e3
        self.t = t

    def frame(self, plan_s):
        """End of a frame; plan_s (RodSequencer.plan_s) is reported and cleared."""
        self.n += 1
        now = time.time()
        if self.every_s <= 0 or now - self.t0 < self.every_s:
            return
        stages = "  ".join(f"{k} {v / self.n:.1f}" for k, v in self.ms.items())
        plans = (f"  | plans {len(plan_s)}: mean {np.mean(plan_s):.2f} s, max {max(plan_s):.2f} s"
                 if plan_s else "")
        notes = "".join(f"  {k} {v / n:.0f}" for k, (v, n) in self.notes.items() if n)
        print(f"perf: {self.n / (now - self.t0):.1f} fps | ms/frame {stages}{plans}"
              + (f" |{notes}" if notes else ""), flush=True)
        self.t0, self.n, self.ms, self.notes = now, 0, {}, {}
        plan_s.clear()


class PlanLog:
    """--plan-log: <dir>/plans-<time>.jsonl, a JSON line per finished plan (RodSequencer's
    plan_log), after a header line with the whole calibration and the parameters.

    contact (the worker process): result, latency_s (request to result, as the loop sees
    it), plan_s and cpu_s (the plan itself, in the worker: cpu_s < plan_s means it waited
    for the CPU), counts (--plan-log-counts), and its inputs: q_start (model angles,
    rad), point, normal, wall_n, wall_p0 -- tools/bench_plan.py run --from replays it.
    home, backout, approach, follow, retarget, escape (in the loop): ok, plan_s, cpu_s.
    settled (once per contact, SETTLED_AFTER_S after it): gap_m, the rod's face off the wall
    by FK of the joint readings, vs planned_m; lag_deg, command - reading per joint."""

    def __init__(self, directory, header):
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, time.strftime("plans-%Y%m%d-%H%M%S.jsonl"))
        self.f = open(self.path, "a", buffering=1)   # line-buffered: a crash keeps what was logged
        self({"kind": "start", **header})

    def __call__(self, rec):
        self.f.write(json.dumps({"t": round(time.time(), 3), **rec}) + "\n")

    def close(self):
        self.f.close()


class TagWindows:
    """Where to look for the board's tags in the next frame. From the board's map (every
    tag's corners, so101.board.tag_corners) and the last pose, each tag's place is
    predicted -- moved on by the image motion between the last two frames -- and windows
    around the tags nearest the target (or the image's middle) are searched, nearest
    first, until `want` tags are found or `max_windows` were searched. A window is the
    predicted square, a margin out on every side (half a tag side, at least
    min_margin_px, and more while the image moves fast). The whole frame only after a
    frame without the board.

    The pose needs a few tags near the target, not every tag in view: the work stays a
    few small windows however many tags the board has (the whole frame on the 2 x 2
    wall, where tags are everywhere in it), and the nearest tags place the target best.
    The window's corner is aligned as in AprilTagDetector.detect, so the corners match
    a whole-frame search."""

    def __init__(self, corners, want=3, max_windows=6, min_margin_px=40):
        self.ids = list(corners)
        self.known = set(self.ids)
        self.pts = np.vstack([corners[i] for i in self.ids])      # (4N, 3), board frame
        self.want, self.max_windows, self.min_margin_px = want, max_windows, min_margin_px
        self.pose = None           # (R, t) board -> camera, last frame
        self.centers = {}          # tag id -> image center, last frame
        self.shift = np.zeros(2)   # the tags' image motion over the last frame, px
        self.windows = []          # this frame's windows (x0, y0, x1, y1)
        self.searched = 0.0        # fraction of the image searched this frame

    def detect(self, detector, img, intr, focus=None):
        """The tags in img (TagPose, ids and corners only). focus: a board point (the
        target) whose tags are searched first."""
        from so101.apriltag_grid import project_points

        h, w = img.shape[:2]
        self.windows = []
        if self.pose is None:
            self.searched = 1.0
            return detector.detect(img, intr, pose=False)
        R, t = self.pose
        uv = project_points(intr, self.pts @ R.T + t).reshape(-1, 4, 2) + self.shift
        lo, hi = uv.min(axis=1), uv.max(axis=1)
        inside = (np.all(np.isfinite(uv), axis=(1, 2)) & np.all(lo >= 2, axis=1)
                  & (hi[:, 0] <= w - 3) & (hi[:, 1] <= h - 3))
        f = np.array([w / 2, h / 2])
        if focus is not None:
            fu = project_points(intr, R @ np.asarray(focus, dtype=float) + t)[0] + self.shift
            f = fu if np.all(np.isfinite(fu)) else f
        dist = np.linalg.norm(uv.mean(axis=1) - f, axis=1)
        found, area = {}, 0
        for k in [k for k in np.argsort(dist) if inside[k]]:
            if len(found) >= self.want or len(self.windows) >= self.max_windows:
                break
            if self.ids[k] in found:     # already in an earlier window
                continue
            m = max(self.min_margin_px, 0.5 * float(np.max(hi[k] - lo[k])), 1.5 * float(np.linalg.norm(self.shift)))
            box = (max(0, int(lo[k, 0] - m)), max(0, int(lo[k, 1] - m)),
                   min(w, int(hi[k, 0] + m) + 1), min(h, int(hi[k, 1] + m) + 1))
            self.windows.append(box)
            area += (box[2] - box[0]) * (box[3] - box[1])
            for d in detector.detect(img, intr, roi=box, pose=False):
                if d.id in self.known and d.id not in found:
                    found[d.id] = d
        self.searched = area / float(w * h)
        return list(found.values())

    def update(self, dets, bp):
        """After so101.board.board_pose on this frame's tags: bp (R, t, err, ids) or None."""
        centers = {d.id: d.corners.mean(axis=0) for d in dets}
        common = [i for i in centers if i in self.centers]
        if bp is None:
            self.shift = np.zeros(2)
        elif common:
            self.shift = np.mean([centers[i] - self.centers[i] for i in common], axis=0)
        self.centers = centers
        self.pose = None if bp is None else (bp[0], bp[1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("target")
    g.add_argument("--calib", default=CALIB_PATH)
    g.add_argument("--board", default=WALL_BOARD_PATH, help="the target wall's layout (tools.make_tag_board --wall)")
    g.add_argument("--smoothing", type=float, default=0.3, help="EMA weight on the new board pose (0-1)")
    g.add_argument("--keep-target-s", type=float, default=10.0,
                   help="keep the target this long after the board was last seen")
    g = p.add_argument_group("contact")
    g.add_argument("--contact-offset", type=float, default=0.008,
                   help="rod face to surface at contact (m); the calibration's error along the normal "
                        "is 3.6 mm rms, max 11")
    g.add_argument("--standoff", type=float, default=0.05, help="pre-contact distance out along the normal (m)")
    g.add_argument("--max-angle-deg", type=float, default=8.0, help="max rod axis off the normal at contact")
    g.add_argument("--clearance", type=float, default=0.03, help="arm body to the wall (m)")
    g.add_argument("--tip-clearance", type=float, default=0.001,
                   help="rod face to the depth wall (m); below --contact-offset to allow for depth noise")
    g.add_argument("--replan-m", type=float, default=0.02,
                   help="transit: stop and replan when the target moved more and re-aiming it failed (below "
                        "this the arm keeps on, and the final straight approach goes to the latest point)")
    g.add_argument("--replan-deg", type=float, default=5.0)
    g.add_argument("--follow-m", type=float, default=0.005, help="at contact: follow moves larger than this")
    g.add_argument("--follow-deg", type=float, default=1.0)
    g.add_argument("--jump-m", type=float, default=0.05, help="at contact: back out and replan on a bigger jump")
    g.add_argument("--jump-deg", type=float, default=10.0)
    g.add_argument("--retry-s", type=float, default=2.0, help="retry an unreachable target this often")
    g.add_argument("--plan-timeout-s", type=float, default=30.0,
                   help="a contact plan still running after this long fails (its worker is restarted)")
    g.add_argument("--max-tries", type=int, default=3,
                   help="give up on a target (release it, tell the ground station) after this many failed "
                        "plans before it is reached")
    g.add_argument("--home-after-s", type=float, default=3.0, help="go home after this long with nothing to do")
    g = p.add_argument_group("motion")
    g.add_argument("--max-step-deg", type=float, default=1.0,
                   help="path sample spacing along a transit, home (deg); also the startup / shutdown step home "
                        "every 50 ms")
    g.add_argument("--approach-step-deg", type=float, default=0.5,
                   help="path sample spacing on the straight lines into and at the wall (deg)")
    g.add_argument("--speed-deg-s", type=float, default=50.0,
                   help="joint speed along a transit, home (deg/s; by the clock, not a step a frame)")
    g.add_argument("--line-speed-deg-s", type=float, default=20.0,
                   help="joint speed on the straight lines into and at the wall (deg/s)")
    g.add_argument("--max-lag-deg", type=float, default=10.0, help="pause while a joint lags its command more")
    g = p.add_argument_group("teleop (ground station TELEOP, leader arm)")
    g.add_argument("--teleop-step-deg", type=float, default=4.0,
                   help="per-tick joint change once caught up with the leader (until then --max-step-deg)")
    g.add_argument("--tilt-range-deg", type=float, default=85.0,
                   help="rod_tilt at a closed / fully open leader gripper is -/+ this (0: held at 0)")
    g.add_argument("--roll-offset-deg", type=float, default=ROLL_OFFSET_DEG, help="B = leader wrist roll + this")
    g = p.add_argument_group("operation")
    g.add_argument("--remote", metavar="SPEC", default=None, help="ground station link, e.g. udp:5005")
    g.add_argument("--link-timeout-s", type=float, default=3.0)
    g.add_argument("--stream-port", type=int, default=None, help="MJPEG video at http://<host>:PORT/stream.mjpg")
    g.add_argument("--stream-width", type=int, default=640, help="MJPEG frame width (px; height to scale)")
    g.add_argument("--stream-quality", type=int, default=60, help="MJPEG JPEG quality (0-100)")
    g.add_argument("--stream-fps", type=float, default=15.0,
                   help="MJPEG frames per second at most. 640 px, quality 60, 15 fps is ~3 Mbit/s; over "
                        "Herelink's IP link (~17 Mbit/s measured) 960 px, 70, 26 fps took 11 Mbit/s and ~0.6 core")
    g.add_argument("--h264-port", type=int, default=None,
                   help="H.264 video over UDP to this port of the ground station (the --remote link's "
                        "peer; real.ground_station --video udp://0.0.0.0:PORT); needs ffmpeg")
    g.add_argument("--h264-host", default=None, help="send the H.264 video here instead of the ground station")
    g.add_argument("--h264-width", type=int, default=1280, help="H.264 frame width (px; height to scale)")
    g.add_argument("--h264-fps", type=float, default=30.0,
                   help="H.264 frames per second at most. The receiver is ~2 frames behind (83 ms at 30 "
                        "fps, 154 at 15 on a laptop loopback)")
    g.add_argument("--h264-kbps", type=int, default=2500, help="H.264 bit rate (Herelink's IP link: ~17 Mbit/s)")
    g.add_argument("--video-out", metavar="raw:PORT", default=None, help="raw BGRx frames for tools/hdmi_out.sh")
    g.add_argument("--display", choices=("window", "none"),
                   default="window" if os.environ.get("DISPLAY") else "none")
    g.add_argument("--port", default=PORT, help="serial port of the arm's motor bus")
    g.add_argument("--hover-port", type=int, default=5007,
                   help="the drone's wall hover (real.wall_hover) on this localhost UDP port: HOVER in the ground "
                        "station (or h in the window) holds the drone at the wall; 0: off")
    g = p.add_argument_group("simulation (sim/run_sim.sh)")
    g.add_argument("--camera", choices=("realsense", "gz"), default="realsense",
                   help="gz: the simulated D435 from Gazebo, through sim/gz_image_bridge.py")
    g.add_argument("--gz-socket", default=None, help="the camera bridge's socket (default: its own default)")
    g.add_argument("--arm", choices=("real", "fake"), default="real",
                   help="fake: no motor bus, a kinematic stand-in (real.fake_arm) that follows the commands")
    g.add_argument("--guard-port", type=int, default=None,
                   help="heartbeat to real.arm_guard on this localhost UDP port (the guard sets it)")
    g.add_argument("--perf-s", type=float, default=5.0,
                   help="print the loop rate, ms per stage and plan times this often (0: never)")
    g.add_argument("--plan-log", metavar="DIR", default=None,
                   help="log every plan (time, CPU, result, inputs) to DIR/plans-<time>.jsonl")
    g.add_argument("--plan-log-counts", action="store_true",
                   help="contact plans also count their FK / IK / wall-check calls (a few %% slower)")
    from real.mavlink_trigger import FC_PORT, add_trigger_args, trigger_from_args
    g.add_argument("--mavlink", metavar="DEVICE", default=FC_PORT or None)
    add_trigger_args(p)
    p.add_argument("--self-test", action="store_true", help="offline test, no hardware")
    args = p.parse_args()
    if args.self_test:
        raise SystemExit(0 if _self_test() else 1)
    raw_port = None
    if args.video_out:
        kind, _, port = args.video_out.partition(":")
        if kind != "raw" or not port.isdigit():
            p.error(f"--video-out {args.video_out!r}: expected raw:PORT")
        raw_port = int(port)

    from real.home_pose import load_home, move_to_home
    import traceback

    from real.arm_guard import Heartbeat
    from real.remote_link import open_command_link
    from real.teleop import TeleopFollower
    from real.rod_common import make_robot, start_robot
    from real.rod_follower import action, motor, read_q
    from real.tag_servo import PoseFilter
    from real.video_stream import H264UdpStreamer, MjpegServer, RawFrameServer
    from so101.apriltag_grid import AprilTagDetector, camera_matrix, project_points
    from so101.board import board_pose, tag_corners, tags_center
    from real.hover_link import HoverLink
    from so101.camera_config import COLOR_EXPOSURE, COLOR_GAIN, RealSenseCamera
    from so101.wall_collision import WallTracker, arm_skeleton, depth_to_points

    board = json.load(open(args.board))
    calib = Calibration(args.calib)
    # k is the camera's (D435 depth vs tag PnP), so it carries over from the calibration
    # board to this one as long as each JSON gives its own board's tags as printed.
    print(f"board: {args.board}, {len(board['circles'])} circles, {board['tag_size_m'] * 1e3:.2f} mm tags"
          + ("" if "print" in board else " (design size: measure the print; if it differs, describe it with "
             "tools.make_tag_board --wall --measured-tag-mm ... --measured-bar-mm ...)"))
    chain, off, lo, hi = calib.chain()
    names = chain.names
    print(f"calibration: {calib.summary}")
    home = load_home()
    if home is not None and home.get("arm") != "rod":
        print("WARNING: calibration/home_pose.json was saved on the old gripper arm -- not using it. "
              "Pose the arm and run python -m real.save_home_pose. Without a home the arm holds instead.")
        home = None
    q_home = np.radians([home[f"{motor(j)}.pos"] for j in names]) + off if home else None

    link = open_command_link(args.remote, args.link_timeout_s) if args.remote else None
    streamer = (MjpegServer(args.stream_port, quality=args.stream_quality, max_width=args.stream_width,
                            max_fps=args.stream_fps) if args.stream_port else None)
    raw_out = RawFrameServer(raw_port) if raw_port else None
    h264 = (H264UdpStreamer(args.h264_port, width=args.h264_width, fps=args.h264_fps, kbps=args.h264_kbps)
            if args.h264_port else None)
    trigger = trigger_from_args(args.mavlink, args) if args.mavlink else None

    # Torque released on disconnect only once the arm is home (set at the end): after an
    # error on the way it holds, for real.arm_guard to bring it home.
    if args.arm == "fake":
        from real.fake_arm import FakeRodArm
        robot = FakeRodArm(start=home)
        print("arm: fake (kinematic stand-in, no motor bus)")
    else:
        robot = make_robot(args.port, max(args.max_step_deg, args.approach_step_deg, args.teleop_step_deg,
                                          (args.speed_deg_s + args.line_speed_deg_s) * MAX_TICK_S)
                           + args.max_lag_deg,
                           release_on_exit=False)
        robot.bus.connect()
        start_robot(robot)
    beat = Heartbeat(args.guard_port)   # from here on real.arm_guard takes over if this process dies
    beat.send("startup", deadline_s=STARTUP_BEAT_S, cfg=dict(
        calib=args.calib, port=args.port, max_step_deg=args.max_step_deg, approach_step_deg=args.approach_step_deg,
        max_lag_deg=args.max_lag_deg, standoff_m=args.standoff, contact_offset_m=args.contact_offset,
        clearance_m=args.clearance, tip_clearance_m=args.tip_clearance))
    if home is not None:
        move_to_home(robot, home=home, step_deg=args.max_step_deg)

    # No depth-to-color alignment (~12 ms a frame on the Jetson): the wall only needs a
    # sparse point cloud, deprojected from the raw depth image and moved into the color
    # camera's frame with the factory extrinsics.
    if args.camera == "gz":
        from sim.gz_camera import DEFAULT_SOCKET, GzCamera
        camera = GzCamera(args.gz_socket or DEFAULT_SOCKET)
        print(f"camera: Gazebo ({args.gz_socket or DEFAULT_SOCKET})")
    else:
        camera = RealSenseCamera(COLOR_EXPOSURE, COLOR_GAIN)
    intr, depth_intr = camera.intr, camera.depth_intr
    depth_R, depth_t = camera.depth_R, camera.depth_t   # p_color = p @ R + t
    hover = HoverLink(args.hover_port) if args.hover_port else None
    K = camera_matrix(intr)
    detector = AprilTagDetector(board["tag_size_m"])
    corners = tag_corners(board)
    tag_windows = TagWindows(corners)
    circle_pts = np.array([c["xyz_m"] for c in board["circles"]])
    tracker = WallTracker(calib.R, calib.t)
    pose_filter = PoseFilter(args.smoothing)

    params = Params(contact_offset_m=args.contact_offset, standoff_m=args.standoff, clearance_m=args.clearance,
                    tip_clearance_m=args.tip_clearance, max_angle_deg=args.max_angle_deg,
                    replan_m=args.replan_m, replan_deg=args.replan_deg, follow_m=args.follow_m,
                    follow_deg=args.follow_deg, jump_m=args.jump_m, jump_deg=args.jump_deg,
                    retry_s=args.retry_s, max_tries=args.max_tries, home_after_s=args.home_after_s,
                    step_rad=math.radians(args.max_step_deg), line_step_rad=math.radians(args.approach_step_deg),
                    speed_rad_s=math.radians(args.speed_deg_s), line_speed_rad_s=math.radians(args.line_speed_deg_s),
                    max_lag_rad=math.radians(args.max_lag_deg))
    # Contact planning takes ~0.3-1 s here and several on the Jetson: in a worker
    # process the video keeps going. Spawned (the camera and link threads run) and
    # warmed up now, so the first click doesn't also wait for the imports. A new
    # target drops the plan for the old one (WorkerPlanner).
    planner = WorkerPlanner()
    plan_log = None
    if args.plan_log:
        # The whole calibration, so a replay plans on this chain after a recalibration too.
        plan_log = PlanLog(args.plan_log, dict(calib_file=args.calib, calib=json.load(open(args.calib)),
                                               params=asdict(params), counts=args.plan_log_counts,
                                               q_home=None if q_home is None else q_home.tolist()))
        print(f"plan log: {plan_log.path}")
    seq = RodSequencer(chain, params, q_home, planner=planner, plan_log=plan_log, count_work=args.plan_log_counts)

    started = link is None
    rc_ok, rc_why = trigger is None, "no trigger"
    # mode "teleop": the leader arm drives the arm (model angles = leader readings + off);
    # engaged once the sequencer has backed out of any contact
    mode, teleop_engaged, leader_roll = "auto", False, None
    t_lo, t_hi, t_lower, t_upper = teleop_limits(chain, off, lo, hi)
    teleop = TeleopFollower(t_lower, t_upper, args.teleop_step_deg, args.max_step_deg, args.max_lag_deg,
                            gripper=False)
    # Last guard before the servos: every command inside the joint limits. The servos' own
    # position limits cover joints 1-4 and A, but B's span its whole turn (for teleop). These
    # are the chain's, with B at teleop's +-179: a teleop hand-back may hold B past the
    # VS's +5, and clamping that to +5 would swing it round at once.
    send_lo, send_hi = np.radians(t_lower), np.radians(t_upper)
    clamped = ()
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):   # Ctrl-C, a closed terminal too: home
        signal.signal(sig, lambda s, _: stop.append(signal.Signals(s).name))
    clicks = []
    if args.display == "window":
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WIN, intr.width, intr.height)
        cv2.setMouseCallback(WIN, lambda ev, x, y, *_: clicks.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    print("At home. " + ("Waiting for start from the ground station." if link else "Click a point on the board."))

    target, next_n, last_seen = None, 1, None
    disagree = 0   # frames in a row the board's tags and the depth wall disagree
    t_disagree_log = 0.0
    disagree_note = None   # (text, time): the last disagree line, for the ground station
    trusted_wall = None   # the depth wall the last time the board agreed with it: what the arm plans against
    alert = None   # (text, time): the last target given up on, for the ground station
    fps, t_prev, t_status = 0.0, time.time(), 0.0
    link_was_ok = False
    q = read_q(robot, names) + off
    perf = Perf(args.perf_s)
    try:
        while not stop:
            perf.lap()
            color, depth_m, _ = camera.wait(5.0)
            perf.lap("wait")
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            h, w = color.shape[:2]

            # --- board
            dets = tag_windows.detect(detector, color, intr, target.x if target is not None else None)
            bp = board_pose(dets, corners, intr, K)
            tag_windows.update(dets, bp)
            perf.lap("tags")
            perf.note("search %", 100 * tag_windows.searched)
            perf.note("gray", float(color[::16, ::16].mean()))   # too dark (< ~40): longer exposure / more gain
            pose, frame, facing_away, circle_uv = None, None, False, None
            if bp is not None:
                R_n, t_n = bp[0], bp[1]
                pose = (R_n, t_n)
                circle_uv = project_points(intr, circle_pts @ R_n.T + t_n)
                f = pose_filter.update(calib.R @ R_n, calib.to_base(t_n))
                frame = BoardFrame(f.R, f.t, calib.k, tags_center(corners, bp[3]))
                if frame.normal @ (np.zeros(3) - frame.anchor) <= 0:
                    facing_away, frame = True, None
                else:
                    last_seen = now
            else:
                pose_filter.reset()

            # --- selection: clicks, the ground station, start / stop, the flight controller
            def stop_arm(why):
                nonlocal target, started, mode
                print(f"{why} -- releasing the target and returning home")
                target = None
                seq.request_home()
                started = link is None
                mode = "auto"

            def pick(u, v):
                nonlocal target, next_n, alert
                t = pick_target(u, v, next_n, pose, board, circle_uv, intr)
                if isinstance(t, str):
                    print(f"click: {t}")
                    return t
                target, next_n, alert = t, next_n + 1, None
                print(f"target #{t.n}: {t.label}")
                return "ok"

            allowed = started and rc_ok
            for x, y in clicks:
                if mode == "teleop":
                    print("click ignored: teleop mode")
                elif allowed:
                    pick(x, y)
                else:
                    print("click ignored: " + ("not started" if rc_ok else "the flight controller says stop"))
            clicks.clear()
            cmds = link.poll() if link is not None else []
            results = {}
            for c in cmds:
                if c.op == "start":
                    if not rc_ok:
                        results[c.seq] = "rc stop"
                    else:
                        if not started:
                            print("remote: START -- click a point on the board")
                        started = True
                elif c.op in ("stop", "home"):
                    stop_arm("remote: STOP")
                elif c.op == "reset_wall":
                    tracker.reset()
                    trusted_wall = None
                elif c.op == "release":
                    if target is not None:
                        print("remote: target released")
                    target = None
                elif c.op == "mode" and c.mode == "teleop" and mode != "teleop":
                    leader = link.leader()
                    if not allowed:
                        results[c.seq] = "not started" if rc_ok else "rc stop"
                    elif leader is None or now - leader.t > args.link_timeout_s:
                        results[c.seq] = "no leader arm data"
                        print("remote: teleop refused -- no leader arm frames from the ground station")
                    else:
                        print("remote: TELEOP -- following the leader arm (slowly until caught up)")
                        mode, target, teleop_engaged = "teleop", None, False
                elif c.op == "mode" and c.mode == "auto" and mode == "teleop":
                    print(f"remote: AUTO -- holding; home in {args.home_after_s:.0f} s unless a point is clicked")
                    mode = "auto"
                elif c.op in ("select_at", "select_id") and mode == "teleop":
                    results[c.seq] = "teleop mode"
                elif c.op == "grid":
                    results[c.seq] = "no grid: the board's circles are fixed"
                elif c.op == "hover_on":   # the drone, not the arm: independent of START / STOP / teleop
                    results[c.seq] = (hover.start(dets, corners, w, h) if hover is not None
                                      else "hover off here (--hover-port 0)")
                elif c.op == "hover_off":
                    if hover is not None:
                        hover.stop("HOVER OFF from the ground station")
                elif c.op in ("select_at", "select_id") and not allowed:
                    results[c.seq] = "not started" if rc_ok else "rc stop"
                elif c.op == "select_at":
                    results[c.seq] = pick(c.u * w, c.v * h)
                elif c.op == "select_id":
                    results[c.seq] = "ok" if target is not None and c.id == target.n else "click the board instead"
            link_ok = link is not None and link.link_ok(now)
            if link_was_ok and not link_ok:
                stop_arm(f"LINK LOST: no word from the ground station for {args.link_timeout_s:.0f} s")
                if hover is not None:
                    hover.stop("ground station link lost")
            link_was_ok = link_ok
            if h264 is not None:   # to the ground station while it is heard (nothing otherwise)
                h264.set_destination(args.h264_host or (link.peer[0] if link_ok else None))
            if trigger is not None:
                requested, rc_why = trigger.poll()
                if requested != rc_ok:
                    rc_ok = requested
                    if not rc_ok:
                        stop_arm(f"flight controller: STOP ({rc_why})")
                    else:
                        print(f"flight controller: start allowed ({rc_why})")
            for c in cmds:
                link.ack(c.seq, results.get(c.seq, "ok"))
            if target is not None and (last_seen is None or now - last_seen > args.keep_target_s):
                print(f"target #{target.n}: board not seen for {args.keep_target_s:.0f} s -- target dropped")
                target = None

            # --- arm, wall, sequencer
            perf.lap("select")
            q = read_q(robot, names) + off
            perf.lap("arm_read")
            anchor = frame.point(target.x) if (frame is not None and target is not None) else (
                frame.anchor if frame is not None else None)
            wall = tracker.update(depth_to_points(depth_m, depth_intr, stride=5) @ depth_R + depth_t,
                                  calib.to_cam_metric(anchor) if anchor is not None else None,
                                  arm_skeleton(chain, q)[0])
            tag_frame = frame
            if frame is not None and wall is not None:
                # The contact is planned on the depth wall; the tags place the target in it.
                frame = snap_to_wall(frame, wall, calib.t)
                disagree = disagree + 1 if frame is None else 0
                if frame is None and now - t_disagree_log >= 1.0:
                    # why: the (filtered) tags' plane vs the depth wall at the tags in view, as checked;
                    # and this frame's tags alone (unfiltered): filter lag vs the tags themselves
                    t_disagree_log = now
                    raw = BoardFrame(calib.R @ bp[0], calib.to_base(bp[1]), calib.k, tag_frame.pivot)
                    note = (f"tags vs depth wall {wall.distance(tag_frame.anchor) * 1e3:+.1f} mm, "
                            f"{_angle_deg(tag_frame.normal, wall.n):.1f} deg at the tags in view (limits "
                            f"{WALL_AGREE_M * 1e3:g} mm, {WALL_AGREE_DEG:g} deg); this frame's tags alone "
                            f"{wall.distance(raw.anchor) * 1e3:+.1f} mm, {_angle_deg(raw.normal, wall.n):.1f} deg; "
                            f"tags {bp[3]}, reproj {bp[2]:.2f} px, arm {seq.state}"
                            + (", pose filter holding a jump" if pose_filter._jumps else ""))
                    print("disagree: " + note, flush=True)
                    disagree_note = (note, now)
                if disagree >= WALL_DISAGREE_FRAMES:
                    print(f"the depth wall disagrees with the board for {disagree} frames -- re-acquiring it")
                    disagree_note = (f"{disagree} frames in a row: the wall is dropped and re-acquired. Last: "
                                     + (disagree_note[0] if disagree_note is not None else "?"), now)
                    tracker.reset()
                    disagree, trusted_wall = 0, None
            # The arm plans against the wall as the board last confirmed it: with the board out
            # of view the tracker may wander onto anything in its band (a hand, the background).
            if frame is not None:
                trusted_wall = wall
            if hover is not None:   # the drone's hover: this frame's tag point and wall plane, its answer
                hover.send(now, frame, wall, calib, depth_m)   # frame: filtered, on the depth wall
                hover.poll(now)
            perf.lap("wall")
            q_cmd = None
            if mode == "teleop":
                leader = link.leader()
                if leader is None or now - leader.t > args.link_timeout_s:
                    stop_arm(f"TELEOP: no leader arm frames for {args.link_timeout_s:.0f} s")
                elif teleop_engaged or seq.state not in ("contact", "backout"):
                    if not teleop_engaged:  # from the last command, so the arm doesn't jump
                        teleop.engage(np.degrees(seq.cmd if seq.cmd is not None else q))
                        teleop_engaged, leader_roll = True, None
                    goal, leader_roll = leader_to_rod(leader.q, t_lo, t_hi, args.tilt_range_deg,
                                                      args.roll_offset_deg, leader_roll)
                    goal = goal + np.degrees(off)
                    q_cmd = np.radians(teleop.update(np.degrees(q), goal, now - leader.t))
                    seq.take_over(q_cmd, now)
            if q_cmd is None:  # also while teleop waits for the back-out of a contact (target released)
                q_cmd = seq.tick(now, q, frame if allowed else None, trusted_wall, target if allowed else None)
            if seq.gave_up is not None and target is seq.gave_up[0]:
                alert = (f"#{target.n} {target.label}: {seq.gave_up[1]} -- "
                         f"gave up after {args.max_tries} tries, pick another point", now)
                print(f"target released, can't plan to {alert[0]}")
                target = None   # the arm holds, then goes home after --home-after-s
            if seq.pending is not None and now - seq._t_plan > args.plan_timeout_s:
                # A hung plan: kill the worker, so the plan fails (BrokenProcessPool) like any other.
                print(f"planner: no result in {args.plan_timeout_s:.0f} s -- restarting it")
                planner.kill()
                planner = seq.planner = WorkerPlanner(warm=False)
            perf.lap("seq")
            q_send = np.clip(q_cmd, send_lo, send_hi)
            now_clamped = tuple(names[i] for i in np.flatnonzero(np.abs(q_send - q_cmd) > math.radians(0.5)))
            if now_clamped != clamped:
                if now_clamped:
                    print("WARNING: command past the joint limits, clamped: " + ", ".join(
                        f"{names[i]} {math.degrees(q_cmd[i] - off[i]):+.1f} deg" for i in range(len(names))
                        if names[i] in now_clamped))
                clamped = now_clamped
            robot.send_action(action(names, q_send - off))
            perf.lap("arm_write")
            beat.send(seq.state, n=None if seq.n is None else seq.n.tolist(),
                      wall=None if trusted_wall is None else [trusted_wall.n.tolist(), trusted_wall.p0.tolist()])

            draw_overlay(color, intr, calib, chain, q, dets, corners, pose, board, circle_uv, target, seq, wall,
                         frame, tag_frame, facing_away, fps, local=link is None, windows=tag_windows.windows)
            draw_hover(color, intr, hover, now)
            if link is not None and (cmds or now - t_status >= 0.5):
                t_status = now
                link.send_status(dict(
                    selected=target.n if target is not None else None,
                    # for the ground station's wall map: the target in the wall frame (mm, as printed)
                    target_xy_mm=None if target is None else [round(float(v) * 1e3, 1) for v in target.x[:2]],
                    target_label=None if target is None else target.label,
                    reached=target is not None and seq.state == "contact" and seq.reached,
                    target_visible=frame is not None, visible=[target.n] if target is not None and frame else [],
                    plan="teleop" if mode == "teleop" else seq.describe(), wall=wall is not None,
                    # for the ground station's "too close" warning only (tools.measure_wall_distance):
                    # from the depth alone, so it doesn't need the board or the wall estimate
                    ahead_m=None if (a := calib.depth_ahead_m(depth_m)) is None else round(a, 3),
                    started=started, rc="off" if trigger is None else "ok" if rc_ok else "stop",
                    mode=mode, teleop=(teleop.state if teleop_engaged else "backing out first")
                    if mode == "teleop" else None,
                    teleop_err=round(teleop.err) if mode == "teleop" and teleop_engaged else None,
                    alert=alert[0] if alert is not None and now - alert[1] < ALERT_S else None,
                    disagree=disagree_note[0] if disagree_note is not None and now - disagree_note[1] < DISAGREE_S
                    else None,
                    hover=hover.describe(now) if hover is not None else None))
            if streamer is not None:
                streamer.publish(color)
            if raw_out is not None:
                raw_out.publish(color)
            if h264 is not None:
                h264.publish(color)
            perf.lap("out")
            perf.frame(seq.plan_s)
            if args.display == "window":
                cv2.imshow(WIN, color)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    stop.append("Esc")
                elif key in (ord("0"), ord("r")):
                    if target is not None:
                        print(f"target #{target.n} released")
                    target = None
                elif key == ord("w"):
                    print("dropping the wall estimate -- re-acquiring it through the board")
                    tracker.reset()
                    trusted_wall = None
                elif key == ord("h") and hover is not None:
                    if hover.engage:
                        hover.stop("h in the window")
                    else:
                        why = hover.start(dets, corners, w, h)
                        if why != "ok":
                            print(f"HOVER: {why}")
    except Exception as e:   # the camera gone, the motor bus, a bug: still back out and go home
        traceback.print_exc()
        stop.append(f"ERROR {e!r}")
    finally:
        try:
            # Esc / a signal / an error: back out of a contact first, then step home.
            print(f"{stop[0] if stop else 'exit'} -- backing out and returning home")
            beat.send("shutdown", deadline_s=SHUTDOWN_BEAT_S)
            t_end = time.time() + 30.0
            while seq.state in ("contact", "backout", "planning") and time.time() < t_end:
                q = read_q(robot, names) + off
                robot.send_action(action(names, np.clip(seq.tick(time.time(), q, None, None, None),
                                                        send_lo, send_hi) - off))
                time.sleep(1.0 / 30)
            if home is not None:
                move_to_home(robot, home=home, step_deg=args.max_step_deg)
            robot.config.disable_torque_on_disconnect = True
            beat.send("done")
        except ConnectionError as e:   # the bus itself: nothing can move the arm now
            print(f"motor bus not answering ({e}) -- can't move the arm. All servos silent at once usually "
                  "means their power dropped (blinking LEDs: overload protection, e.g. after a collision)")
        finally:
            planner.shutdown(wait=False, cancel_futures=True)
            if plan_log is not None:
                plan_log.close()
            if hover is not None:
                hover.stop(f"rod_servo quitting ({stop[0] if stop else 'exit'})")
                for _ in range(3):   # tell wall_hover: it hands the drone back to Position
                    hover.send(time.time(), None, None, calib, np.zeros((4, 4), np.float32))
                    time.sleep(0.05)
                hover.close()
            camera.stop()
            if args.display == "window":
                cv2.destroyAllWindows()
            if trigger is not None:
                trigger.close()
            robot.disconnect()
            for out in (link, streamer, raw_out, h264):
                if out is not None:
                    out.close()


# ------------------------------------------------------------ self-test


def _self_test():
    """Offline: a simulated arm (rate-limited) on the calibrated rod chain, a board
    and its wall in front of it. Follows a target through slow moves, a jump, a
    short and a long occlusion, a switch, an unreachable target (kept, retried),
    and a release. Checks the wall clearance every tick and the contact pose."""
    from so101.ik import axis_angle_to_matrix
    from so101.wall_collision import Wall

    calib = Calibration(CALIB_PATH)
    chain, off, lo, hi = calib.chain()
    q_home = np.clip(np.radians([-1.8, 1.8, 90.7, -93.8, -84.0, 4.2]) + off, chain.lower, chain.upper)
    pts = json.load(open(os.path.join(os.path.dirname(CALIB_PATH), "tag_calibration_points.json")))["points"]
    cap = pts[29]   # a board pose the arm reached during the calibration, touching circle_xyz_m
    R0 = calib.R @ np.array(cap["R_cam_board"])
    board = json.load(open(WALL_BOARD_PATH))
    c1 = np.array(next(c["xyz_m"] for c in board["circles"] if c["name"] == "C1"))
    # the wall in that pose with C1 on the touched circle (base = t0 + k R0 x); the other
    # targets where the A4 board's (1,-2) and (1,-1) were, (far) out of reach
    t0 = calib.to_base(np.array(cap["t_cam_board"])) + calib.k * (R0 @ (np.array(cap["circle_xyz_m"]) - c1))
    # jump_m: the script's jump (4 cm) must be one -- the mechanism is tested, not the default
    params = Params(home_after_s=1.0, retry_s=0.5, jump_m=0.03)
    logs = []
    plans = []
    seq = RodSequencer(chain, params, q_home, log=lambda s: logs.append(f"{now:6.1f}  {s}"),
                       plan_log=lambda rec: plans.append(json.loads(json.dumps(rec))), count_work=True)
    rng = np.random.default_rng(0)
    state = {"t": t0.copy(), "R": R0.copy(), "visible": True}

    def frame_now():
        if not state["visible"]:
            return None
        return BoardFrame(state["R"], state["t"] + rng.normal(0, 0.0003, 3), calib.k, c1)   # C1's tags in view

    def wall_now():   # the depth wall: the board plane, 1 mm noise
        n = state["R"][:, 2]
        return Wall(n, state["t"] + rng.normal(0, 0.001) * n)

    q = q_home.copy()
    now, dt = 0.0, 1 / 30
    t1 = Target(1, c1, "C1")
    t2 = Target(2, c1 + [-0.1128, -0.0564, 0.0], "board (-113, -56) mm from C1")
    far = Target(3, c1 + [0.7308, 0.0564, 0.0], "far")
    target = t1
    events, worst_body, contact_err = [], -1.0, []
    wall = wall_now()
    script_t = {}

    def at_contact():
        return seq.state == "contact" and seq.reached and seq._done

    phase = "go1"
    for k in range(30 * 400):
        now += dt
        if k % 15 == 0:
            wall = wall_now()   # the depth fit updates the wall now and then
        # --- script
        if phase == "go1" and at_contact():
            phase, script_t["slow"] = "slow", now
        elif phase == "slow":   # the board drifts 2 cm sideways over 4 s
            state["t"] = state["t"] + state["R"][:, 0] * 0.02 * dt / 4
            if now - script_t["slow"] > 4 and at_contact():
                phase = "jump"
                state["t"] = state["t"] + state["R"][:, 1] * 0.04
                events.append("jumped")
        elif phase == "jump" and at_contact():
            phase, script_t["hide"] = "hide_short", now
            state["visible"] = False
        elif phase == "hide_short" and now - script_t["hide"] > 0.5:
            state["visible"] = True
            if at_contact():
                phase, script_t["hide"], script_t["hide_log"] = "hide_long", now, len(logs)
                state["visible"] = False
        elif phase == "hide_long" and now - script_t["hide"] > 3.0:
            state["visible"] = True
            if any("returning home" in s for s in logs[script_t["hide_log"]:]):
                events.append("homed while lost")
            phase = "resume"
        elif phase == "resume" and at_contact():
            events.append("resumed")
            phase, target = "switch", t2
        elif phase == "switch" and at_contact() and seq.target is t2:
            events.append("switched")
            phase, target, script_t["far"] = "far", far, now
        elif phase == "far" and (seq.gave_up is not None or now - script_t["far"] > 10.0):
            fails = sum("#3 far" in s and ("holding" in s or "giving up" in s) for s in logs)
            events.append(f"far: {fails} tries" + (", gave up" if seq.gave_up and seq.gave_up[0] is far else ""))
            script_t["far_logs"] = len(logs)
            phase, target, script_t["far_end"] = "far_after", far, now   # still selected: no more tries
        elif phase == "far_after" and now - script_t["far_end"] > 3.0:
            more = sum("#3 far" in s for s in logs[script_t["far_logs"]:])
            events.append(f"far: {more} tries after giving up")
            phase, target = "back1", t1
        elif phase == "back1" and at_contact() and seq.target is t1:
            phase, target, script_t["rel"] = "release", None, now
        elif phase == "release" and seq.at_home and seq.state == "idle":
            events.append("released and home")
            break
        # --- step: the camera sees the board as the script left it, laid onto the depth wall
        fr = frame_now()
        if fr is not None:
            fr = snap_to_wall(fr, wall, calib.t)
        cmd = seq.tick(now, q, fr, wall, target)
        q = q + np.clip(cmd - q, -np.radians(3), np.radians(3))
        if seq.model is not None:
            pts_, req = seq.model.points(q)
            body = req > params.tip_clearance_m + 1e-9
            worst_body = max(worst_body, float(np.max(req[body] - seq.model.wall.distance(pts_[body]))))
        if at_contact() and fr is not None and np.max(np.abs(q - cmd)) < 1e-6:
            T = chain.fk(q)
            goal = BoardFrame(state["R"], state["t"], calib.k).point(target.x) + params.contact_offset_m * state["R"][:, 2]
            contact_err.append((np.linalg.norm(T[:3, 3] - goal), _angle_deg(T[:3, 2], -state["R"][:, 2])))

    for s in logs:
        print("  " + s)
    ce = np.array(contact_err) if contact_err else np.zeros((1, 2))
    print(f"events: {events}")
    print(f"contact samples {len(contact_err)}: face error median {np.median(ce[:, 0]) * 1e3:.1f} mm, "
          f"max {ce[:, 0].max() * 1e3:.1f} mm; axis max {ce[:, 1].max():.1f} deg; "
          f"worst body clearance violation {worst_body * 1e3:+.1f} mm; ended {seq.describe()} at {now:.0f} s")
    ok = (events[:1] == ["jumped"] and "homed while lost" in events and "resumed" in events
          and "switched" in events and f"far: {params.max_tries} tries, gave up" in events
          and "far: 0 tries after giving up" in events
          and "released and home" in events and worst_body <= 1e-4 and len(contact_err) > 50
          and np.median(ce[:, 0]) < 0.003 and ce[:, 1].max() < params.max_angle_deg + 1
          and any("target jumped" in s for s in logs) and any("going home" in s or "board lost" in s for s in logs))
    contact = [r for r in plans if r["kind"] == "contact"]
    kinds = sorted({r["kind"] for r in plans})
    print(f"plan log: {len(plans)} plans ({', '.join(kinds)}), {len(contact)} contact, "
          f"{sum(r['ok'] for r in contact)} ok, {sum(r['plan_s'] for r in contact):.1f} s planning")
    for kind in ("follow", "retarget"):
        ms = [r["plan_s"] * 1e3 for r in plans if r["kind"] == kind]
        if ms:
            print(f"{kind}: {len(ms)} in the loop, mean {np.mean(ms):.1f} ms, max {max(ms):.1f} ms, "
                  f"{sum(ms):.0f} ms in all")
    # the far target is turned down by reach_check, before any IK (no FK at all); the rest are planned
    pre = [r for r in contact if "pre-check" in str(r.get("result"))]
    ok = (ok and len(contact) >= params.max_tries + 3 and len(pre) >= params.max_tries
          and all(r["counts"]["fk"] > 0 for r in contact if r not in pre)
          and all(r["plan_s"] < 0.05 for r in pre)
          and {"approach", "backout", "follow"} <= set(kinds))
    ok = _snap_self_test(calib, R0, t0) and ok
    ok = _windows_self_test() and ok
    ok = _escape_self_test(chain, q_home) and ok
    ok = _retarget_self_test(chain, q_home, R0, t0, calib.k, c1 + [-0.1128, 0.0, 0.0]) and ok
    ok = _teleop_self_test(chain, off, lo, hi, q_home) and ok
    print("rod servo self-test:", "ok" if ok else "FAILED")
    return ok


def _snap_self_test(calib, R0, t0):
    """snap_to_wall: a board seen 4 deg tilted and 6 mm off the depth wall lands on it,
    normal and all; one past WALL_AGREE_DEG / WALL_AGREE_M is refused."""
    from so101.ik import axis_angle_to_matrix
    from so101.wall_collision import Wall

    cam = calib.t
    wall = Wall(R0[:, 2], t0)
    x = np.array([0.12, 0.05, 0.0])                       # a board point off the origin
    tilt = axis_angle_to_matrix(R0[:, 0], math.radians(4.0))
    seen = BoardFrame(tilt @ R0, t0 + 0.006 * (t0 - cam) / np.linalg.norm(t0 - cam), calib.k)
    snapped = snap_to_wall(seen, wall, cam)
    true_p = BoardFrame(R0, t0, calib.k).point(x)
    far = BoardFrame(axis_angle_to_matrix(R0[:, 0], math.radians(WALL_AGREE_DEG + 2)) @ R0, t0, calib.k)
    off_m = BoardFrame(R0, t0 + (WALL_AGREE_M + 0.005) * R0[:, 2], calib.k)
    checks = [snapped is not None and _angle_deg(snapped.normal, wall.n) < 1e-6
              and abs(wall.distance(snapped.point(x))) < 1e-9 and abs(wall.distance(snapped.t)) < 1e-9,
              snapped is not None and np.linalg.norm(snapped.point(x) - true_p) < 0.001,
              snap_to_wall(far, wall, cam) is None, snap_to_wall(off_m, wall, cam) is None]
    # A large board (the 2 x 2 wall) seen 0.6 m from its origin: the tags in view place
    # their own surroundings right but are tilted 3 deg. Snapped at them (the pivot) a target
    # 4 cm away lands right; at the origin, the tilt puts the origin 3 cm off the wall: refused.
    xp = np.array([0.6, 0.0, 0.0])
    true = BoardFrame(R0, t0, calib.k)
    R_tilt = axis_angle_to_matrix(R0[:, 1], math.radians(3.0)) @ R0
    t_tilt = true.point(xp) - calib.k * (R_tilt @ xp)
    xt = xp + np.array([0.03, -0.02, 0.0])
    at_pivot = snap_to_wall(BoardFrame(R_tilt, t_tilt, calib.k, xp), wall, cam)
    at_origin = snap_to_wall(BoardFrame(R_tilt, t_tilt, calib.k), wall, cam)
    err_pivot = np.linalg.norm(at_pivot.point(xt) - true.point(xt)) if at_pivot else float("nan")
    checks += [at_pivot is not None and err_pivot < 0.001 and abs(wall.distance(at_pivot.anchor)) < 1e-9,
               at_origin is None]
    print(f"snap to wall: {sum(checks)}/{len(checks)} checks; a point 13 cm off the origin, seen 4 deg tilted and "
          f"6 mm off: {np.linalg.norm(seen.point(x) - true_p) * 1e3:.1f} mm -> "
          f"{np.linalg.norm(snapped.point(x) - true_p) * 1e3 if snapped else float('nan'):.1f} mm; "
          f"wall seen 0.6 m from its origin, 3 deg tilt: target {err_pivot * 1e3:.2f} mm off snapped at the tags, "
          f"origin {abs(wall.distance(t_tilt)) * 1e3:.0f} mm off the wall ({'refused' if at_origin is None else 'USED'})")
    return all(checks)


def _windows_self_test():
    """TagWindows on synthetic views of the 2 x 2 wall (calibration/wall_board.json): a
    camera 0.3-0.5 m away sweeps across it (up to ~1 cm a frame, turning a little) while a
    target is set on C1, then C4. Each frame only windows around the tags predicted nearest
    the target are searched; the whole frame only when the board was lost. Checks that the
    board is found in nearly every frame, that the target is placed to within a few mm,
    and that the windows cover a small part of the image."""
    import pyrealsense2 as rs

    from so101.apriltag_grid import AprilTagDetector, camera_matrix
    from so101.board import board_pose, tag_corners

    board = json.load(open(WALL_BOARD_PATH))
    corners = tag_corners(board)
    intr = rs.intrinsics()
    intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy = 1280, 720, 920.0, 920.0, 640.0, 360.0
    intr.model, intr.coeffs = rs.distortion.none, [0.0] * 5
    K = camera_matrix(intr)
    # the wall as an image, 4 px/mm (tags only), and texture px -> board m
    S, half = 4000.0, np.array(board["sheets"]["TL"]["page_mm"]) / 1000   # one page each way from the seams
    tex = np.full((round(2 * half[1] * S), round(2 * half[0] * S)), 255, np.uint8)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    side = round(board["tag_size_m"] * S)
    for t in board["tags"]:
        u0, v0 = round((t["xyz_m"][0] + half[0]) * S - side / 2), round((half[1] - t["xyz_m"][1]) * S - side / 2)
        tex[v0:v0 + side, u0:u0 + side] = cv2.aruco.generateImageMarker(dic, t["id"], side, borderBits=1)
    A = np.array([[1 / S, 0, -half[0]], [0, -1 / S, half[1]], [0, 0, 1]])
    circles = {c["name"]: np.array(c["xyz_m"]) for c in board["circles"]}
    rng = np.random.default_rng(1)
    detector, windows = AprilTagDetector(board["tag_size_m"]), TagWindows(corners)
    n, seen, errs, found, area, full = 150, 0, [], [], [], 0
    for k in range(n):
        s = k / (n - 1)
        look = circles["C1"] + s * (circles["C4"] - circles["C1"]) + [0.12 * math.sin(6 * s), 0.05 * math.sin(9 * s), 0]
        z = 0.4 + 0.1 * math.sin(5 * s)
        R = np.diag([1.0, -1.0, -1.0]) @ cv2.Rodrigues(np.radians([8 * math.sin(4 * s), 8 * math.cos(3 * s), 5 * s]))[0]
        t = np.array([0.0, 0.0, z]) - R @ look            # board -> camera, the camera's axis through `look`
        H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
        img = cv2.warpPerspective(tex, H, (1280, 720), flags=cv2.INTER_LINEAR, borderValue=120)
        img = np.clip(cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        focus = circles["C1"] if s < 0.5 else circles["C4"]
        full += windows.pose is None
        dets = windows.detect(detector, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), intr, focus)
        bp = board_pose(dets, corners, intr, K)
        windows.update(dets, bp)
        area.append(windows.searched)
        if bp is not None:
            seen += 1
            found.append(len(bp[3]))
            errs.append(np.linalg.norm((bp[0] @ focus + bp[1]) - (R @ focus + t)))
    e = np.array(errs) if errs else np.array([np.inf])
    checks = [seen >= 0.97 * n, np.median(e) < 0.002, np.percentile(e, 95) < 0.006, np.median(found) >= 2,
              np.mean(area) < 0.3, full <= 3]
    print(f"tag windows: {sum(checks)}/{len(checks)} checks; board in {seen}/{n} frames, {np.median(found):.0f} tags "
          f"(median), target error median {np.median(e) * 1e3:.2f} mm, 95% {np.percentile(e, 95) * 1e3:.2f} mm; "
          f"searched {np.mean(area) * 100:.0f}% of the image on average, whole frame {full}x")
    return all(checks)


class _SlowPlanner:
    """Plans at once, but hands the result over only after `ticks` polls: planning latency."""

    def __init__(self, ticks):
        self.ticks = ticks

    def submit(self, fn, *args):
        out, left = fn(*args), [self.ticks]

        class Done:
            def done(self):
                left[0] -= 1
                return left[0] <= 0

            def result(self):
                return out
        return Done()

    def cancel(self):
        pass

    def shutdown(self, **_):
        pass


def _retarget_self_test(chain, q_home, R0, t0, k, x):
    """A board shaking all the time (+-15 mm and +-10 mm at 0.5 and 0.8 Hz, +-2 deg) and plans
    taking 1.5 s: re-aimed on the move the arm reaches the contact without a replan; with no
    re-aim, replanning past 1 cm / 3 deg, it gets there too -- replanning on the move, each
    new plan joined from where the arm is by then (stopping for each, it never did)."""
    from so101.ik import axis_angle_to_matrix
    from so101.wall_collision import Wall

    def board(t):
        R = axis_angle_to_matrix(R0[:, 1], math.radians(2.0) * math.sin(2 * math.pi * t / 1.7)) @ R0
        return BoardFrame(R, t0 + R0[:, 0] * 0.015 * math.sin(math.pi * t) + R0[:, 1] * 0.010 * math.sin(
            2 * math.pi * t / 1.3), k)

    out = {}
    for retarget in (True, False):
        logs = []
        # the old way: no re-aim, and replanning past 1 cm / 3 deg
        params = Params(home_after_s=1e9) if retarget else Params(home_after_s=1e9, replan_m=0.01, replan_deg=3.0)
        seq = RodSequencer(chain, params, q_home, planner=_SlowPlanner(45), log=logs.append)
        if not retarget:
            seq._retarget = lambda point, n: None
        target, q, t_reach, wall = Target(1, x, "target"), q_home.copy(), None, None
        for tick in range(30 * 40):
            now = tick / 30
            fr = board(now)
            if tick % 15 == 0:
                wall = Wall(fr.normal, fr.t)
            fr = snap_to_wall(fr, wall, np.zeros(3) + t0 - 0.3 * R0[:, 2])
            q = q + np.clip(seq.tick(now, q, fr, wall, target) - q, -np.radians(3), np.radians(3))
            if seq.state == "contact" and seq.reached:
                t_reach = now
                break
        out[retarget] = (t_reach, sum("replanning" in s for s in logs), sum("joined on the move" in s for s in logs))
    (t_on, n_on, _), (t_off, n_off, j_off) = out[True], out[False]
    checks = [t_on is not None, n_on <= 1, t_off is not None, n_off > n_on, j_off >= 1]
    show = lambda t: "never (40 s)" if t is None else f"{t:.1f} s"  # noqa: E731
    print(f"retarget: {sum(checks)}/{len(checks)} checks; shaking board, 1.5 s plans: contact after {show(t_on)} "
          f"({n_on} replans) re-aiming on the move, {show(t_off)} ({n_off} replans, {j_off} joined on the move) "
          f"replanning on the move")
    return all(checks)


def _escape_self_test(chain, q_home):
    """A wall 10 mm into the arm's clearance while holding: from a contact pose, backed away
    from once with the rod's axis kept; near home, where that would swing the rod, stepped
    home instead; nothing while the board is out of view, nor at home."""
    from so101.wall_collision import Wall

    q_contact = np.clip(np.radians([-6.8, 46.2, 16.0, -57.1, -90.0, -6.7]), chain.lower, chain.upper)
    q_near_home = np.clip(q_home + np.radians([0.0, 30.0, -20.0, 0.0, -60.0, 20.0]), chain.lower, chain.upper)
    seen = BoardFrame(np.eye(3), np.zeros(3))

    def wall_into(q, depth_m):
        """A wall facing the base in front of the rod, depth_m into the arm's clearance at q."""
        tip = chain.fk(q)[:3, 3]
        n = -tip * [1.0, 1.0, 0.0]
        n /= np.linalg.norm(n)
        p = Params()
        pts, req = ArmCollisionModel(chain, Wall(n, tip), clearance=p.clearance_m,
                                     tip_clearance=p.tip_clearance_m).points(q)
        worst = np.max(req - (pts - tip) @ n)       # violation with the wall through the tip
        return Wall(n, tip + (depth_m - worst) * n)

    def run(q0, at_home, frames, wall):
        logs = []
        seq = RodSequencer(chain, Params(home_after_s=1e9), q_home, log=logs.append)
        if not at_home:
            seq.take_over(q0, 0.0)
        q = q0.copy()
        for k, fr in enumerate(frames):
            q = q + np.clip(seq.tick(k / 30, q, fr, wall, None) - q, -np.radians(3), np.radians(3))
        return logs, q

    wall = wall_into(q_contact, 0.01)
    logs, q = run(q_contact, False, [seen] * 300, wall)
    axis = _angle_deg(chain.fk(q)[:3, 2], chain.fk(q_contact)[:3, 2])
    model = ArmCollisionModel(chain, wall, clearance=Params().clearance_m, tip_clearance=Params().tip_clearance_m)
    near, q_near = run(q_near_home, False, [seen] * 300, wall_into(q_near_home, 0.01))
    unseen, _ = run(q_contact, False, [None] * 100, wall_into(q_contact, 0.01))
    home, _ = run(q_home, True, [seen] * 100, wall_into(q_home, 0.01))
    moved = lambda logs: any("backing away" in s or "returning home" in s for s in logs)  # noqa: E731
    escapes = sum("backing away" in s for s in logs)
    checks = [escapes == 1, axis < 2.0, model.violation(q) < 0,
              not any("backing away" in s for s in near) and np.allclose(q_near, q_home, atol=1e-6),
              not moved(unseen), not moved(home)]
    print(f"escape: {sum(checks)}/{len(checks)} checks; from a contact {escapes} back-away, rod axis turned "
          f"{axis:.1f} deg, clearance violation {model.violation(q_contact) * 1e3:+.0f} -> "
          f"{model.violation(q) * 1e3:+.0f} mm; near home: {'stepped home' if checks[3] else 'NOT home'}")
    return all(checks)


def _teleop_self_test(chain, off, lo, hi, q_home):
    """The leader mapping, and teleop taking the arm over and handing it back (AUTO: home)."""
    from real.teleop import TeleopFollower

    lo_d, hi_d = np.degrees(lo), np.degrees(hi)
    rod = lambda q, tilt=85.0: leader_to_rod(q, lo_d, hi_d, tilt)[0]  # noqa: E731
    checks = [
        np.allclose(rod([-4.4, 2.8, 96.0, -74.9, 87.7, 50]), [-4.4, 2.8, 96.0, -74.9, -92.3, 0], atol=0.01),
        np.isclose(rod([0, 0, 0, 0, 90, 0])[5], -85) and np.isclose(rod([0, 0, 0, 0, 90, 100])[5], 85),
        rod([0, 0, 0, 0, 90, 100], tilt=0.0)[5] == 0,
        np.isclose(rod([0, 0, 0, 0, 80, 50])[4], lo_d[4]) and np.isclose(rod([0, 0, 0, 0, -170, 50])[4], hi_d[4]),
    ]
    # teleop's B: +-179, the leader's roll copied (offset 0 here) and unwrapped as it turns
    t_lo, t_hi, t_lower, t_upper = teleop_limits(chain, off, lo, hi)
    def sweep(rolls):  # (B, A) per leader roll (any angle; the leader reports it wrapped)
        out, track = [], None
        for r in rolls:
            q, track = leader_to_rod([0, 0, 0, 0, (r + 180.0) % 360.0 - 180.0, 100], t_lo, t_hi, 85.0, 0.0, track)
            out.append(q[4:])
        return np.array(out)

    one_turn = sweep(np.arange(0.0, 361.0, 5.0) - 180.0)          # leader -180 -> +180
    up_down = sweep(np.r_[np.arange(0.0, 400.0, 5.0), np.arange(400.0, -1.0, -5.0)])  # 400 deg and back
    checks += [
        np.allclose([t_lo[4], t_hi[4]], [-179, 179]) and np.isclose(t_upper[4] - t_lower[4], 358),
        np.allclose(one_turn[:, 0], np.clip(np.arange(0.0, 361.0, 5.0) - 180.0, -179, 179)),
        np.all(one_turn[:, 1] == 85),                               # A never flips
        np.max(np.abs(np.diff(up_down[:, 0]))) <= 5.0,              # B never jumps
        np.isclose(up_down[:, 0].max(), 179) and np.isclose(up_down[-1, 0], 0),  # end stop, then back
    ]
    # leader 10 deg off home on every joint (servo readings), rod tilted 20 deg; then B to
    # +150, outside the VS's limits, before AUTO takes over
    home_r = np.degrees(q_home - off)
    leader = list(home_r[:4] + [10, -10, 10, 10]) + [home_r[4] + 10 - ROLL_OFFSET_DEG, 50 + 20 / 85 * 50]
    trod = lambda q: leader_to_rod(q, t_lo, t_hi, 85.0)[0] + np.degrees(off)  # noqa: E731
    seq = RodSequencer(chain, Params(home_after_s=1.0), q_home, log=lambda s: None)
    teleop = TeleopFollower(t_lower, t_upper, 4.0, 1.0, 10.0, gripper=False)
    q, now = q_home.copy(), 0.0
    seq.tick(now, q, None, None, None)
    teleop.engage(np.degrees(seq.cmd))

    def follow(s):
        nonlocal q, now
        for _ in range(round(30 * s)):
            now += 1 / 30
            cmd = np.radians(teleop.update(np.degrees(q), trod(leader), 0.0))
            seq.take_over(cmd, now)
            q = q + np.clip(cmd - q, -np.radians(3), np.radians(3))

    follow(3.0)
    checks += [teleop.aligned, np.allclose(np.degrees(q), np.clip(trod(leader), t_lower, t_upper), atol=0.01),
               seq.state == "idle", seq.target is None and not seq.at_home]
    leader[4] = 150.0 - ROLL_OFFSET_DEG
    follow(3.0)
    checks += [np.isclose(np.degrees(q - off)[4], 150.0, atol=0.01)]
    for _ in range(450):  # AUTO: hold for home_after_s, then home (B from +150)
        now += 1 / 30
        q = q + np.clip(seq.tick(now, q, None, None, None) - q, -np.radians(3), np.radians(3))
    checks += [seq.at_home, np.allclose(q, q_home, atol=1e-6)]
    print(f"teleop: {sum(map(bool, checks))}/{len(checks)} checks")
    return all(map(bool, checks))


if __name__ == "__main__":
    main()
