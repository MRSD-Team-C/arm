"""Shared pieces of the rod arm's camera-driven scripts (real.hover_test, real.rod_servo).

  Calibration     calibration/tag_robot_calibration.json (real/calibrate_tag_robot.py):
                  camera -> base, tag scale k, rod lengths D and L, and joint zero
                  offsets, applied in software: model angle = servo reading + offset;
                  depth_ahead_m: the base's distance to what the camera sees ahead
  plan_contact    wall-safe path to a perpendicular contact pose: IK with the rod's
                  spare DOF pulled to ROD_Q_REST, straight approach along the normal,
                  transit around the wall (so101.wall_collision)
  count_work      calls of the planner's building blocks (FK, IK, wall checks) while
                  planning: its work, the same on any machine
  make_robot / start_robot
                  the rod follower with the visual-servo motor setup
"""

import json
import math
import os
from contextlib import contextmanager

import numpy as np

import so101.ik as ik_mod
from so101.ik import Chain, ROD_Q_REST, ROD_TIP_LINK, ROD_URDF, ik_approach
from so101.wall_collision import ArmCollisionModel, plan_line, plan_to_joints

CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
CALIB_PATH = os.path.join(CALIB_DIR, "tag_robot_calibration.json")
BOARD_PATH = os.path.join(CALIB_DIR, "tag_board.json")            # the older 13-circle board (bench_plan's scenarios)
WALL_BOARD_PATH = os.path.join(CALIB_DIR, "wall_board.json")      # the target wall, rod_servo's (make_tag_board --wall)
ARM_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7A000362-if00"
PORT = ARM_PORT if os.path.exists(ARM_PORT) else "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"


# shoulder_lift/elbow_flex stalled short of target under the default gains
# (P=16, I=0 -- no integral term to cancel gravity droop), and the defaults made
# the tip shake near the target after long moves even more than P=30, I=6, D=32
# did. Tuned per joint on the real arm (the two carry different loads).
HEAVY_JOINTS_PID = {"shoulder_lift": (25, 15, 32), "elbow_flex": (20, 15, 32)}


class PlanError(Exception):
    pass


class Calibration:
    """Camera->base, tag scale, rod lengths and joint zero offsets.

    Camera points from tag poses scale by k: base = R (k c) + t. D435 depth points
    are metric already (the fit's depth check agrees with k): base = R c + t.
    """

    def __init__(self, path=CALIB_PATH, data=None):
        """From the file at path, or from its parsed content (data), e.g. as a plan log keeps it."""
        c = data if data is not None else json.load(open(path))
        self.R, self.t, self.k = np.array(c["R"]), np.array(c["t"]), float(c["tag_scale_k"])
        self.tag_size_m = float(c["tag_size_m"])
        kin = c["kinematics"]
        self.D, self.L = float(kin["D_m"]), float(kin["L_m"])
        self.offsets_deg = kin.get("joint_zero_offsets_deg") or {
            "wrist_roll": kin["wrist_roll_zero_offset_deg"], "rod_tilt": kin["rod_tilt_zero_offset_deg"]}
        self.summary = (f"{c['captures']} captures, rms {c['position_rms_mm']:.1f} mm, LOO {c['loo_rms_mm']:.1f} mm, "
                        f"k {self.k:.4f}")

    def to_base(self, p_cam):
        """Tag-pose camera point(s) -> base."""
        return (self.k * np.asarray(p_cam)) @ self.R.T + self.t

    def to_cam(self, p_base):
        """Base point(s) -> tag-pose camera frame (same pixels as the metric frame)."""
        return ((np.asarray(p_base) - self.t) @ self.R) / self.k

    def to_cam_metric(self, p_base):
        """Base point(s) -> metric camera frame (depth)."""
        return (np.asarray(p_base) - self.t) @ self.R

    def chain(self):
        """(chain with the fitted D and L and narrowed limits, offsets rad, reading limits lo, hi rad).

        The chain works in model angles. Its limits are those model angles whose servo
        readings (model - offset) stay inside the URDF limits."""
        chain = Chain(ROD_URDF, tip=ROD_TIP_LINK)
        j = {x["name"]: x for x in chain.path}
        j["rod_tilt"]["T"][2, 3] = -(self.D + j["wrist_roll"]["T"][1, 3])   # D runs from wrist_flex's axis
        j["rod_tip_joint"]["T"][2, 3] = -self.L
        off = np.radians([self.offsets_deg.get(n, 0.0) for n in chain.names])
        lo, hi = chain.lower.copy(), chain.upper.copy()
        chain.lower, chain.upper = np.maximum(lo, lo + off), np.minimum(hi, hi + off)
        return chain, off, lo, hi

    def depth_ahead_m(self, depth_m):
        """The arm base's distance to what the camera sees straight ahead, from the depth
        alone (no tags, no plane fit): the median depth of the image's central third
        (depth_m in metres, 0 = no reading), along the optical axis, less the base's own
        depth -- the base-to-wall distance for a wall facing the camera. The median
        looks past the arm while it covers less than half of that region. A few
        thousand pixels: no real cost.

        0.0 where that region has almost no readings: closer than the D435's minimum
        range (~0.2 m at 848x480) or the lens covered -- or, less likely, nothing
        within its range at all (open sky)."""
        h, w = depth_m.shape
        roi = depth_m[h // 3:2 * h // 3:4, w // 3:2 * w // 3:4]
        z = roi[roi > 0]
        if z.size < roi.size // 5:
            return 0.0
        return float(np.median(z)) - float(self.to_cam_metric(np.zeros(3))[2])


REACH_MARGIN_M = 0.005   # reach_check: slack for the IK's position tolerance


def _reach_geometry(chain):
    """What reach_check needs from the chain, computed once: the pan axis (point, direction),
    the shoulder (2nd joint) origin at pan 0, the farthest the last joint's origin can be from
    the shoulder (the segments between their origins, all in a line), and the last joint's
    origin from the tip in the tip frame, split along the rod axis (z: a) and across it (r)."""
    geo = getattr(chain, "_reach_geo", None)
    if geo is None:
        T, axes, org = chain.fk(np.zeros(chain.dof), frames=True)
        v = T[:3, :3].T @ (org[-1] - T[:3, 3])   # tip -> last joint origin, tip frame
        geo = dict(pan_p=org[0], pan_a=axes[0], shoulder=org[1],
                   reach=float(np.sum(np.linalg.norm(np.diff(org[1:], axis=0), axis=1))),
                   a=float(v[2]), r=float(np.hypot(v[0], v[1])))
        chain._reach_geo = geo
    return geo


def reach_check(chain, face, n, max_angle_deg):
    """None, or why the rod's face can't be at `face` with its axis within max_angle_deg of -n
    (outward normal n) -- from the link lengths alone, in microseconds, before the IK (which
    takes seconds to give up on such a point). Never rejects a reachable pose: the last
    joint's origin must be within r + |a| * 2 sin(angle / 2) of face - a n (the rod back from
    the face, along the normal), and the segments from the shoulder to it, all in a line, are
    the farthest it can be from the shoulder, which turns with the pan within its limits."""
    g = _reach_geometry(chain)
    want = face - g["a"] * n   # the last joint's origin, rod exactly along -n
    slack = g["r"] + abs(g["a"]) * 2 * math.sin(math.radians(max_angle_deg) / 2) + REACH_MARGIN_M
    a = g["pan_a"]
    s = g["shoulder"] - g["pan_p"]
    t = np.linspace(chain.lower[0], chain.upper[0], 361)[:, None]
    # the shoulder at each pan angle (Rodrigues about the pan axis)
    s_t = g["pan_p"] + s * np.cos(t) + np.cross(a, s) * np.sin(t) + a * (a @ s) * (1 - np.cos(t))
    d = float(np.min(np.linalg.norm(want - s_t, axis=1)))
    if d > g["reach"] + slack:
        return (f"out of reach (pre-check: the wrist would be {d * 1e3:.0f} mm from the shoulder, "
                f"the arm reaches {(g['reach'] + slack) * 1e3:.0f} mm)")
    return None


def plan_contact(chain, model, q_start, point, n, offset, standoff, max_angle_deg, prefix=(), min_line=0.01):
    """Wall-safe path to put the rod's face `offset` out from `point` on a surface
    with outward normal `n` (base frame), the rod's axis along -n.

    The contact pose is solved first (IK seeded from q_start, spare DOF pulled to
    ROD_Q_REST); a straight line along the normal leads back out to `standoff`
    (shorter where joint limits stop it, down to min_line); the transit to that
    pre-contact pose goes around the wall (`model`, an ArmCollisionModel). With
    `prefix` (waypoints starting at q_start, e.g. a back-out) the transit starts
    from its end.

    Returns dict(prefix, transit, line (contact -> pre-contact), q_contact, q_pre,
    angle_deg, kind, standoff_m); raises PlanError with the reason.
    """
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    point = np.asarray(point, dtype=float)
    why = reach_check(chain, point + offset * n, n, max_angle_deg)
    if why is not None:
        raise PlanError(why)
    q_c, ok, err, ang = ik_approach(chain, point + offset * n, -n, q0=q_start, q_rest=ROD_Q_REST)
    if not ok:
        raise PlanError(f"out of reach ({err * 1e3:.0f} mm short)")
    if np.degrees(ang) > max_angle_deg:
        raise PlanError(f"the rod only gets within {np.degrees(ang):.1f} deg of the normal there")
    if model.violation(q_c) > 0:
        raise PlanError("the arm would come within the clearance of the wall there")
    line = plan_line(chain, model, q_c, point + standoff * n, -n, min_length=min(min_line, standoff - offset))
    if line is None:
        raise PlanError("no straight approach along the normal (joint limits or the wall)")
    start = prefix[-1] if len(prefix) else q_start
    transit = plan_to_joints(chain, model, start, line["q_goal"])
    if transit is None:
        raise PlanError("no wall-safe path to the approach point")
    return dict(prefix=list(prefix), transit=transit["waypoints"], line=line["waypoints"], q_contact=q_c,
                q_pre=line["q_goal"], angle_deg=float(np.degrees(ang)), kind=transit["kind"],
                standoff_m=offset + line["length_m"])


COUNTED = {   # name: (owner, attribute) of what count_work counts
    "fk": (Chain, "fk"),
    "jacobian": (Chain, "jacobian"),
    "ik_solve": (ik_mod, "_ik_single"),
    "ik_approach_solve": (ik_mod, "_ik_approach_single"),
    "wall_check": (ArmCollisionModel, "violation"),
}


@contextmanager
def count_work():
    """Count the COUNTED calls in this process while inside: yields {name: calls}.
    Not thread-safe; the wrappers cost a few percent of the planning time."""
    counts = dict.fromkeys(COUNTED, 0)
    saved = {key: getattr(owner, attr) for key, (owner, attr) in COUNTED.items()}
    for key, (owner, attr) in COUNTED.items():
        def wrapped(*a, _fn=saved[key], _key=key, **kw):
            counts[_key] += 1
            return _fn(*a, **kw)
        setattr(owner, attr, wrapped)
    try:
        yield counts
    finally:
        for key, (owner, attr) in COUNTED.items():
            setattr(owner, attr, saved[key])


def make_robot(port=PORT, max_relative_deg=None, release_on_exit=False):
    """SO101RodFollower; max_relative_deg caps each joint's command relative to its measured position."""
    from lerobot.robots.so_follower import SO101FollowerConfig
    from real.rod_follower import SO101RodFollower, motor

    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "rod_tilt"]
    return SO101RodFollower(SO101FollowerConfig(
        port=port, id=ROBOT_ID,
        max_relative_target=None if max_relative_deg is None else {motor(j): max_relative_deg for j in names},
        disable_torque_on_disconnect=release_on_exit,
    ))


def start_robot(robot):
    """Torque on, holding where the arm is, with the visual servo's gains on the heavy joints.

    The bus must be connected (robot.bus.connect()). The servos go limp for a moment
    while they are configured."""
    if not robot.bus.is_calibrated:
        robot.bus.disconnect(disable_torque=False)
        raise SystemExit("motor calibration differs from the calibration file -- run tools.write_wrist_ab_calibration")
    robot.bus.sync_write("Goal_Position", robot.bus.sync_read("Present_Position"))
    robot.configure()
    with robot.bus.torque_disabled():
        for m, (kp, ki, kd) in HEAVY_JOINTS_PID.items():
            robot.bus.write("P_Coefficient", m, kp)
            robot.bus.write("I_Coefficient", m, ki)
            robot.bus.write("D_Coefficient", m, kd)
