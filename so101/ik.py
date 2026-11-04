"""Simple inverse kinematics for the SO-101 arm.

Parses the URDF in this directory, builds forward kinematics for the 5-DOF
chain base_link -> gripper_frame_link, and solves IK with damped least squares.

Only numpy is required.

    python -m so101.ik                       # run the self-test
    python -m so101.ik 0.20 0.0 0.15         # solve for a target position
    python -m so101.ik --rod [x y z]         # the same on the 6-DOF rod arm

Note on DOF: the arm has 5 revolute joints (shoulder_pan, shoulder_lift,
elbow_flex, wrist_flex, wrist_roll), so it cannot reach an arbitrary 6-DOF
pose.  The wrist yaw is tied to the shoulder_pan plane.  Use mode="position"
for reachable 3-DOF goals, or mode="pose" to also chase an orientation in a
least-squares sense.
"""

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
URDF = os.path.join(MODELS, "so101_new_calib.urdf")

BASE_LINK = "base_link"
TIP_LINK = "gripper_frame_link"

# Gripper replaced by servo A (joint rod_tilt) and a straight rod: 6 DOF.
ROD_URDF = os.path.join(MODELS, "so101_rod.urdf")
ROD_TIP_LINK = "rod_tip_link"
# Rest pose for the rod chain's spare DOF: wrist_roll = -90 deg keeps servo A's
# axis across wrist_flex's, away from the singularity at wrist_roll = rod_tilt = 0.
ROD_Q_REST = np.radians([np.nan, np.nan, np.nan, np.nan, -90.0, np.nan])

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]


# ---------------------------------------------------------------- transforms


def rpy_to_matrix(roll, pitch, yaw):
    """URDF fixed-axis rpy convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def transform(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def axis_angle_to_matrix(axis, angle):
    """Rodrigues' formula; axis must be unit length."""
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def rotation_log(R):
    """Rotation matrix -> rotation vector (axis * angle)."""
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-9:
        return np.zeros(3)
    if theta > np.pi - 1e-6:
        # Near pi the skew part vanishes; recover the axis from R + I.
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] > 1e-9:
            axis = A[:, k] / axis[k]
        return axis / np.linalg.norm(axis) * theta
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (theta / (2.0 * np.sin(theta)))


# ---------------------------------------------------------------- URDF chain


class Chain:
    """Serial kinematic chain extracted from a URDF."""

    def __init__(self, urdf_path=URDF, base=BASE_LINK, tip=TIP_LINK):
        joints = {}
        child_of = {}
        for j in ET.parse(urdf_path).getroot().findall("joint"):
            origin = j.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
            axis_el = j.find("axis")
            axis = [float(v) for v in axis_el.get("xyz").split()] if axis_el is not None else [0, 0, 1]
            limit = j.find("limit")
            info = {
                "name": j.get("name"),
                "type": j.get("type"),
                "parent": j.find("parent").get("link"),
                "child": j.find("child").get("link"),
                "T": transform(xyz, rpy),
                "axis": np.array(axis, dtype=float),
                "lower": float(limit.get("lower")) if limit is not None else 0.0,
                "upper": float(limit.get("upper")) if limit is not None else 0.0,
            }
            if np.linalg.norm(info["axis"]) > 1e-12:
                info["axis"] /= np.linalg.norm(info["axis"])
            joints[info["name"]] = info
            child_of[info["child"]] = info

        # Walk up from the tip to the base, then reverse.
        path, link = [], tip
        while link != base:
            if link not in child_of:
                raise ValueError("no path from %s to %s" % (base, tip))
            j = child_of[link]
            path.append(j)
            link = j["parent"]
        self.path = list(reversed(path))

        self.actuated = [j for j in self.path if j["type"] != "fixed"]
        self.names = [j["name"] for j in self.actuated]
        self.lower = np.array([j["lower"] for j in self.actuated])
        self.upper = np.array([j["upper"] for j in self.actuated])

    @property
    def dof(self):
        return len(self.actuated)

    def fk(self, q, frames=False):
        """Forward kinematics.  Returns the 4x4 tip pose in the base frame.

        With frames=True also returns, per actuated joint, its world-frame axis
        and origin (used to build the Jacobian).
        """
        q = np.asarray(q, dtype=float)
        T = np.eye(4)
        axes, origins = [], []
        i = 0
        for j in self.path:
            T = T @ j["T"]
            if j["type"] != "fixed":
                axes.append(T[:3, :3] @ j["axis"])
                origins.append(T[:3, 3].copy())
                R = np.eye(4)
                R[:3, :3] = axis_angle_to_matrix(j["axis"], q[i])
                T = T @ R
                i += 1
        if frames:
            return T, np.array(axes), np.array(origins)
        return T

    def jacobian(self, q):
        """6 x dof geometric Jacobian [linear; angular] in the base frame."""
        T, axes, origins = self.fk(q, frames=True)
        # One cross product for all joints: np.cross has a high per-call cost on 3-vectors.
        return np.vstack([np.cross(axes, T[:3, 3] - origins).T, axes.T])


# ----------------------------------------------------------------------- IK


def ik(
    chain,
    target_position,
    target_rotation=None,
    q0=None,
    mode="position",
    damping=0.05,
    max_iters=200,
    tol=1e-4,
    orientation_weight=0.3,
    step_limit=0.2,
    restarts=8,
    seed=0,
):
    """Damped-least-squares IK, with random restarts to escape local minima.

    mode="position" tracks the tip position only (3 tasks, 5 DOF -> redundant).
    mode="pose" also tracks target_rotation, in a least-squares sense since the
    5-DOF arm cannot hit every orientation.

    If q0 is given, it is tried first; any further attempts (up to `restarts`
    total) use random seeds within the joint limits, keeping the best result.

    Returns (q, converged, error).  `error` is the position error in metres, or
    the norm of the weighted 6-vector residual in pose mode.
    """
    if mode not in ("position", "pose"):
        raise ValueError("mode must be 'position' or 'pose'")
    if mode == "pose" and target_rotation is None:
        raise ValueError("mode='pose' needs target_rotation")

    rng = np.random.default_rng(seed)
    starts = [np.array(q0, dtype=float)] if q0 is not None else []
    while len(starts) < max(1, restarts):
        starts.append(rng.uniform(chain.lower, chain.upper))

    best = (starts[0], False, np.inf)
    for start in starts:
        q, ok, err = _ik_single(
            chain, target_position, target_rotation, start, mode,
            damping, max_iters, tol, orientation_weight, step_limit,
        )
        if ok:
            return q, True, err
        if err < best[2]:
            best = (q, ok, err)
    return best


def ik_approach(
    chain,
    target_position,
    approach,
    q0=None,
    axis=(0.0, 0.0, 1.0),
    damping=0.05,
    max_iters=150,
    tol=1e-4,
    step_limit=0.2,
    restarts=8,
    seed=0,
    pose_seed=True,
    q_rest=None,
    rest_gain=0.3,
):
    """IK for a tip position plus an approach direction: a 6D contact pose
    without the roll about the approach axis, which does not matter for contact.

    The position is the primary task and is met whenever it is reachable; tool
    `axis` (tip frame; +Z points out of the tip) is turned toward `approach`
    (base frame) with the joint freedom left over, in the null space of the
    position task. The 5-DOF gripper arm can only aim within its vertical plane
    through the target, so the axis gets as close as it allows. The 6-DOF rod
    arm has one DOF to spare: q_rest (rad, NaN = don't care, e.g. ROD_Q_REST)
    pulls toward it in the null space of both tasks.

    q0 is tried first, then (pose_seed) a least-squares pose-IK solution; further
    attempts (up to `restarts` total) use random seeds within the joint limits,
    and with q_rest each seed is tried again, right after it, with its rest joints
    at rest. Among converged attempts the smallest angle wins, and among those
    within 0.5 deg the one nearest q_rest. The attempts stop early once the best
    answer has been found again: aimed within 0.5 deg and within 1 deg of q_rest;
    or aimed and two attempts within 0.5 deg of the best rest distance (the spare
    DOF can't get nearer q_rest there); or not aimed, but three converged attempts
    within 0.1 deg of the best angle. For small steps along a path, pass q0 with
    restarts=1 and pose_seed=False to stay on the same branch.

    Returns (q, converged, position_error_m, angle_rad): converged means the
    position is within tol; angle_rad is what is left between axis and approach.
    """
    a = np.asarray(approach, dtype=float)
    a = a / np.linalg.norm(a)
    axis = np.asarray(axis, dtype=float)
    target = np.asarray(target_position, dtype=float)
    rng = np.random.default_rng(seed)
    starts = [np.array(q0, dtype=float)] if q0 is not None else []
    # Least-squares pose IK lands in the right basin for the aim far more
    # often than random seeds do.
    if pose_seed or not starts:
        starts.append(ik(chain, target, _frame_with_axis(axis, a), mode="pose",
                         max_iters=100, restarts=2, seed=seed)[0])
    while len(starts) < max(1, restarts):
        starts.append(rng.uniform(chain.lower, chain.upper))
    rest = None if q_rest is None else np.asarray(q_rest, dtype=float)
    if rest is not None:
        # Self-motion branches meet only at singularities, which the null-space
        # pull cannot cross: also try every seed with its rest joints at rest.
        # Each right after its seed, so both branches come up before an early stop.
        starts = [s2 for s in starts for s2 in (s, np.where(np.isnan(rest), s, rest))]

    def rest_cost(q):
        return 0.0 if rest is None else float(np.nansum(np.abs(q - rest)))

    def key(res):
        aimed = res[1] and res[3] < np.radians(0.5)
        return (not res[1], not aimed, rest_cost(res[0]) if aimed else res[3])

    best, keys = None, []
    for start in starts:
        res = _ik_approach_single(chain, target, a, axis, start, damping, max_iters, tol, step_limit,
                                  q_rest=q_rest, rest_gain=rest_gain)
        keys.append(key(res))
        if best is None or keys[-1] < key(best):
            best = res
        unconverged, unaimed, cost = key(best)
        # Stop once the best answer comes up again: further seeds land on it too
        # (measured on logged contact plans: same outcomes, < 2 deg off).
        if not unaimed and (cost < np.radians(1.0)
                            or sum(not k[1] and k[2] <= cost + np.radians(0.5) for k in keys) >= 2):
            break
        if unaimed and not unconverged and sum(not k[0] and k[2] <= cost + np.radians(0.1) for k in keys) >= 3:
            break
    return best


def _frame_with_axis(axis, a):
    """A rotation taking tip-frame `axis` onto base-frame direction `a`."""
    c = np.cross(axis, a)
    s = np.linalg.norm(c)
    angle = np.arctan2(s, float(axis @ a))
    if s < 1e-9:
        if angle < 1.0:
            return np.eye(3)
        perp = np.cross(axis, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(axis, [0.0, 1.0, 0.0])
        return axis_angle_to_matrix(perp / np.linalg.norm(perp), np.pi)
    return axis_angle_to_matrix(c / s, angle)


def _ik_approach_single(chain, target, a, axis, q0, damping, max_iters, tol, step_limit,
                        rot_gain=0.5, max_rot_step=0.3, q_rest=None, rest_gain=0.3):
    q = np.clip(np.array(q0, dtype=float), chain.lower, chain.upper)
    eye = np.eye(chain.dof)
    lam2 = damping ** 2
    rest = None if q_rest is None else np.asarray(q_rest, dtype=float)
    for _ in range(max_iters):
        T = chain.fk(q)
        e_pos = target - T[:3, 3]
        z = T[:3, :3] @ axis
        c = np.cross(z, a)
        s = np.linalg.norm(c)
        angle = np.arctan2(s, float(z @ a))
        # Rotation vector that turns z onto a (also valid past 90 degrees).
        e_rot = c / s * min(angle, max_rot_step) * rot_gain if s > 1e-9 else np.zeros(3)

        J_full = chain.jacobian(q)
        free = np.ones(chain.dof, dtype=bool)
        for _ in range(chain.dof):
            # Joints on a limit that the step pushes further are locked out, so
            # the rest of the arm takes up their share instead of stalling.
            J = J_full * free
            J1, J2 = J[:3], J[3:]
            dq1 = J1.T @ np.linalg.solve(J1 @ J1.T + lam2 * np.eye(3), e_pos)
            norm = np.linalg.norm(dq1)
            if norm > step_limit:
                dq1 *= step_limit / norm
            # Exact null space of the position task, so aiming never moves the tip.
            N = (eye - np.linalg.pinv(J1, rcond=1e-4) @ J1) * free
            J2N = J2 @ N
            dq2 = N @ (J2N.T @ np.linalg.solve(J2N @ J2N.T + lam2 * np.eye(3), e_rot - J2 @ dq1))
            dq = dq1 + dq2
            if rest is not None:
                # Null space of position + aim (rotation about the tool axis is free).
                Jt = np.vstack([J1, (np.eye(3) - np.outer(z, z)) @ J2])
                Nt = (eye - np.linalg.pinv(Jt, rcond=1e-4) @ Jt) * free
                dq = dq + Nt @ np.nan_to_num(rest_gain * (rest - q))
            blocked = free & (((q <= chain.lower + 1e-9) & (dq < 0)) | ((q >= chain.upper - 1e-9) & (dq > 0)))
            if not blocked.any():
                break
            free &= ~blocked

        q_next = np.clip(q + dq, chain.lower, chain.upper)
        if np.linalg.norm(e_pos) < tol and np.max(np.abs(q_next - q)) < 1e-5:
            break
        q = q_next

    # Joint limits can bend the projected steps off the position task: polish it.
    q, _, _ = _ik_single(chain, target, None, q, "position", damping, 100, tol, 0.0, step_limit)
    T = chain.fk(q)
    err = float(np.linalg.norm(target - T[:3, 3]))
    z = T[:3, :3] @ axis
    angle = float(np.arctan2(np.linalg.norm(np.cross(z, a)), float(z @ a)))
    return q, err < tol, err, angle


def _ik_single(
    chain, target_position, target_rotation, q0, mode,
    damping, max_iters, tol, orientation_weight, step_limit,
):
    target_position = np.asarray(target_position, dtype=float)
    q = np.clip(np.array(q0, dtype=float), chain.lower, chain.upper)

    err = np.inf
    for _ in range(max_iters):
        T = chain.fk(q)
        e = target_position - T[:3, 3]
        if mode == "pose":
            e_rot = rotation_log(target_rotation @ T[:3, :3].T)
            residual = np.concatenate([e, orientation_weight * e_rot])
            J = chain.jacobian(q)
            J = np.vstack([J[:3], orientation_weight * J[3:]])
        else:
            residual = e
            J = chain.jacobian(q)[:3]

        err = np.linalg.norm(residual)
        if err < tol:
            return q, True, err

        # dq = J^T (J J^T + lambda^2 I)^-1 e
        A = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
        dq = J.T @ np.linalg.solve(A, residual)

        norm = np.linalg.norm(dq)
        if norm > step_limit:
            dq *= step_limit / norm
        q = np.clip(q + dq, chain.lower, chain.upper)

    return q, False, err


# --------------------------------------------------------------------- main


def _self_test(chain, q_rest=None):
    """Pick random reachable poses via FK, then check IK recovers them."""
    rng = np.random.default_rng(0)
    failures = 0
    trials = 200
    worst = 0.0
    for _ in range(trials):
        q_true = rng.uniform(chain.lower, chain.upper)
        goal = chain.fk(q_true)[:3, 3]
        q, ok, err = ik(chain, goal, q0=np.zeros(chain.dof))
        worst = max(worst, err)
        if not ok:
            failures += 1
    print("self-test: %d/%d converged, worst error %.2e m" % (trials - failures, trials, worst))

    # Position plus approach axis, from poses the arm can actually take.
    approach_failures, worst_angle = 0, 0.0
    for _ in range(20):
        T = chain.fk(rng.uniform(chain.lower * 0.8, chain.upper * 0.8))
        q, ok, err, angle = ik_approach(chain, T[:3, 3], T[:3, 2], q0=np.zeros(chain.dof), restarts=6,
                                        q_rest=q_rest)
        worst_angle = max(worst_angle, np.degrees(angle))
        if not ok or angle > np.radians(5.0):
            approach_failures += 1
    print("approach self-test: %d/20 ok, worst axis error %.1f deg" % (20 - approach_failures, worst_angle))
    return failures == 0 and approach_failures == 0


def main(argv):
    rod = argv[:1] == ["--rod"]
    argv = argv[1:] if rod else argv
    tip = ROD_TIP_LINK if rod else TIP_LINK
    chain = Chain(ROD_URDF, tip=tip) if rod else Chain()
    print("chain: %s -> %s" % (BASE_LINK, tip))
    print("joints: %s" % ", ".join(chain.names))
    print("home pose: %s\n" % np.round(chain.fk(np.zeros(chain.dof))[:3, 3], 4))

    if len(argv) == 3:
        goal = np.array([float(v) for v in argv])
        q, ok, err = ik(chain, goal)
        print("target   : %s" % np.round(goal, 4))
        print("solution : %s" % np.round(q, 4))
        print("degrees  : %s" % np.round(np.degrees(q), 2))
        print("reached  : %s" % np.round(chain.fk(q)[:3, 3], 4))
        print("error    : %.4f m (%s)" % (err, "converged" if ok else "NOT converged"))
        return 0 if ok else 1

    if argv:
        print("usage: python -m so101.ik [--rod] [x y z]", file=sys.stderr)
        return 2

    return 0 if _self_test(chain, ROD_Q_REST if rod else None) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
