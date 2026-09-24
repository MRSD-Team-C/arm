"""Simple inverse kinematics for the SO-101 arm.

Parses the URDF in this directory, builds forward kinematics for the 5-DOF
chain base_link -> gripper_frame_link, and solves IK with damped least squares.

Only numpy is required.

    python -m so101.ik                       # run the self-test
    python -m so101.ik 0.20 0.0 0.15         # solve for a target position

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

URDF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "so101_new_calib.urdf")

BASE_LINK = "base_link"
TIP_LINK = "gripper_frame_link"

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
        p = T[:3, 3]
        J = np.zeros((6, self.dof))
        for i in range(self.dof):
            J[:3, i] = np.cross(axes[i], p - origins[i])
            J[3:, i] = axes[i]
        return J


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


def _self_test(chain):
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
    return failures == 0


def main(argv):
    chain = Chain()
    print("chain: %s -> %s" % (BASE_LINK, TIP_LINK))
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
        print("usage: python -m so101.ik [x y z]", file=sys.stderr)
        return 2

    return 0 if _self_test(chain) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
