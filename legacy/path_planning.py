"""Joint-space path planning for the SO-101 arm.

Built entirely on so101.ik.Chain/ik -- no MuJoCo dependency, same convention
as so101/ik.py. See test_path_planning.py for the MuJoCo scene, random
target generation, and execution of the planned trajectory.

    python -m legacy.path_planning     # run the self-test
"""

import sys

import numpy as np

from so101.ik import Chain, ik

GRIPPER_OPEN = 1.74533
GRIPPER_CLOSED = -0.17453  # confirmed closed in the viewer

DEFAULT_MARGIN = 0.05
DEFAULT_APPROACH_STEPS = 40
DEFAULT_FINAL_STEPS = 25


def _ease(t):
    """Cosine ease-in/ease-out, t in [0, 1]."""
    t = np.clip(t, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def _interp(q_a, q_b, n):
    """n eased waypoints from q_a to q_b, inclusive of both ends."""
    q_a = np.asarray(q_a, dtype=float)
    q_b = np.asarray(q_b, dtype=float)
    if n <= 1:
        return [q_b.copy()]
    return [q_a + (q_b - q_a) * _ease(i / (n - 1)) for i in range(n)]


def plan_touch(
    chain,
    q_start,
    target_position,
    approach_dir=None,
    margin=DEFAULT_MARGIN,
    approach_steps=DEFAULT_APPROACH_STEPS,
    final_steps=DEFAULT_FINAL_STEPS,
):
    """Plan a joint-space trajectory that closes the gripper and moves the
    tip from q_start to touch target_position.

    approach_dir: unit vector (3,) pointing away from the target surface,
    into free space -- the arm backs off along this direction before coming
    straight in, instead of taking a blind joint-space path to the final
    pose. Defaults to radially away from the base (normalize(target_position))
    if not given.

    Returns dict(waypoints=[q, ...], gripper=GRIPPER_CLOSED, converged=bool,
    error=float) where converged/error reflect the final touch-pose IK solve.
    """
    target_position = np.asarray(target_position, dtype=float)
    q_start = np.asarray(q_start, dtype=float)

    if approach_dir is None:
        approach_dir = target_position / np.linalg.norm(target_position)
    else:
        approach_dir = np.asarray(approach_dir, dtype=float)
        approach_dir = approach_dir / np.linalg.norm(approach_dir)

    pre_target = target_position + margin * approach_dir

    q_pre, _, _ = ik(chain, pre_target, q0=q_start)
    q_touch, converged, error = ik(chain, target_position, q0=q_pre)

    waypoints = _interp(q_start, q_pre, approach_steps)
    waypoints += _interp(q_pre, q_touch, final_steps)[1:]

    return dict(
        waypoints=waypoints,
        gripper=GRIPPER_CLOSED,
        converged=bool(converged),
        error=float(error),
        q_pre=q_pre,
        q_touch=q_touch,
    )


def _self_test():
    """Plan a touch onto random reachable points and verify the last
    waypoint's FK lands within tolerance of the target."""
    chain = Chain()
    rng = np.random.default_rng(0)
    q_home = np.zeros(chain.dof)
    trials = 20
    tol = 5e-3
    ok_count = 0
    n_waypoints = 0
    for _ in range(trials):
        q_true = rng.uniform(chain.lower, chain.upper)
        target = chain.fk(q_true)[:3, 3]
        result = plan_touch(chain, q_home, target)
        n_waypoints = len(result["waypoints"])
        tip = chain.fk(result["waypoints"][-1])[:3, 3]
        if np.linalg.norm(tip - target) < tol:
            ok_count += 1

    print(
        "path_planning self-test: %d/%d touch targets reached (waypoints per plan=%d)"
        % (ok_count, trials, n_waypoints)
    )
    return ok_count == trials


if __name__ == "__main__":
    sys.exit(0 if _self_test() else 1)
