"""Visual/functional test for path_planning.plan_touch: sample a random
point inside the volume enclosed by the (ceiling-mounted, hanging) scene's 5
test walls (not on any wall surface), mark it with a red dot, and drive the
SO-101's closed gripper to reach it.

Requires: pip install mujoco (>= 2.3 for mujoco.viewer)

    python -m legacy.test_path_planning                  # one trial, viewer
    python -m legacy.test_path_planning --trials 5        # repeat with fresh random points
    python -m legacy.test_path_planning --no-viewer       # headless pass/fail
"""

import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101.ik import Chain
from legacy.path_planning import plan_touch

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")   # legacy/models: the MuJoCo scenes
SCENE = os.path.join(MODELS, "scene_inverted.xml")

# Compact "folded" reference pose -- same constant as web_ik_control.py's
# FOLDED_POSE. Starting from qpos=0 is already self-colliding (arm fully
# extended, hanging into itself), so the arm starts folded instead.
FOLDED_POSE = np.array([0.0, np.radians(92.045), np.radians(8.698), np.radians(91.516), 0.0])

WALL_NAMES = ["wall_front", "wall_left", "wall_right", "wall_above", "wall_below"]

# Inward-facing normal for each wall (points from the panel back toward the
# arm's free workspace) -- all walls are axis-aligned boxes with no rotation
# in scene.xml, so this is just which axis/sign each wall bounds. Used to
# figure out which side of each wall is "inside" the enclosure.
WALL_INWARD_DIR = {
    "wall_front": np.array([-1.0, 0.0, 0.0]),
    "wall_left": np.array([0.0, -1.0, 0.0]),
    "wall_right": np.array([0.0, 1.0, 0.0]),
    "wall_above": np.array([0.0, 0.0, -1.0]),
    "wall_below": np.array([0.0, 0.0, 1.0]),
}

EDGE_MARGIN = 0.03      # keep sampled points this far from every wall surface
OPEN_SIDE_DEPTH = 0.20  # box "depth" along the un-walled (base-facing) axis
SAMPLE_RETRIES = 20
STEPS_PER_WAYPOINT = 3
SETTLE_STEPS = 200


def compute_interior_bounds(model, margin=EDGE_MARGIN, open_depth=OPEN_SIDE_DEPTH):
    """[min, max] per axis for the free-space volume enclosed by the 5 walls,
    inset by `margin` from every wall surface. The base-facing side has no
    wall, so its bound is synthesized as `open_depth` back from the opposite
    (walled) bound on that axis.
    """
    bounds = [[None, None], [None, None], [None, None]]
    for wall in WALL_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wall)
        pos = model.geom_pos[gid]
        size = model.geom_size[gid]  # box half-extents
        inward = WALL_INWARD_DIR[wall]
        axis = int(np.argmin(size))
        inner_face = pos[axis] + inward[axis] * size[axis]
        if inward[axis] > 0:
            bounds[axis][0] = inner_face + margin  # wall bounds the minimum
        else:
            bounds[axis][1] = inner_face - margin  # wall bounds the maximum

    for axis in range(3):
        lo, hi = bounds[axis]
        if lo is None:
            bounds[axis][0] = hi - open_depth
        elif hi is None:
            bounds[axis][1] = lo + open_depth

    return bounds


def sample_interior_point(bounds, rng):
    return np.array([rng.uniform(lo, hi) for lo, hi in bounds])


def draw_marker(viewer, pos, rgba=(1.0, 0.0, 0.0, 1.0), size=0.008):
    scn = viewer.user_scn
    scn.ngeom = 0
    mujoco.mjv_initGeom(
        scn.geoms[0],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        size * np.ones(3),
        np.array(pos, dtype=float),
        np.eye(3).flatten(),
        np.array(rgba, dtype=float),
    )
    scn.ngeom = 1


def run_trial(model, data, chain, actuator_ids, gripper_actuator, tip_site,
               bounds, base_pos, base_mat, rng, tol, viewer=None):
    q_start = data.qpos[[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                          for n in chain.names]]
    for _ in range(SAMPLE_RETRIES):
        target = sample_interior_point(bounds, rng)  # world frame (matches the walls/marker)
        target_base = base_mat.T @ (target - base_pos)  # so101.ik.Chain works in the base's own frame
        result = plan_touch(chain, q_start, target_base)
        if result["converged"]:
            break
    else:
        print("target %s: IK did not converge after %d samples, using best effort"
              % (np.round(target, 4), SAMPLE_RETRIES))

    print("target   : %s" % np.round(target, 4))
    print("converged: %s (final IK error %.4f m)" % (result["converged"], result["error"]))

    if viewer is not None:
        draw_marker(viewer, target)

    for q in result["waypoints"]:
        data.ctrl[actuator_ids] = q
        data.ctrl[gripper_actuator] = result["gripper"]
        for _ in range(STEPS_PER_WAYPOINT):
            step_start = time.time()
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()
                dt = model.opt.timestep - (time.time() - step_start)
                if dt > 0:
                    time.sleep(dt)

    for _ in range(SETTLE_STEPS):
        mujoco.mj_step(model, data)
        if viewer is not None:
            viewer.sync()

    tip = data.site_xpos[tip_site].copy()
    error = float(np.linalg.norm(tip - target))
    passed = error < tol
    print("tip      : %s" % np.round(tip, 4))
    print("distance : %.4f m (tol %.4f m)" % (error, tol))
    print("%s\n" % ("PASS" if passed else "FAIL"))
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--tol", type=float, default=0.02, help="success threshold, metres")
    parser.add_argument("--margin", type=float, default=EDGE_MARGIN,
                         help="clearance kept from every wall surface, metres")
    parser.add_argument("--depth", type=float, default=OPEN_SIDE_DEPTH,
                         help="box depth along the open (base-facing) side, metres")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true", help="run headless")
    args = parser.parse_args()

    chain = Chain()
    rng = np.random.default_rng(args.seed)

    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    bounds = compute_interior_bounds(model, margin=args.margin, open_depth=args.depth)

    actuator_ids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in chain.names
    ])
    gripper_actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    tip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    for name, angle in zip(chain.names, FOLDED_POSE):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = angle
    mujoco.mj_forward(model, data)

    # so101.ik.Chain solves in the arm base's own local frame, but sampled
    # targets/walls are read in world coordinates -- convert between them
    # using the base body's world pose (a 180deg flip + z-offset here). The
    # base has no joint of its own, so this pose is fixed and only needs
    # computing once.
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    base_pos = data.xpos[base_id].copy()
    base_mat = data.xmat[base_id].reshape(3, 3).copy()

    results = []
    if args.no_viewer:
        for _ in range(args.trials):
            results.append(run_trial(model, data, chain, actuator_ids, gripper_actuator,
                                      tip_site, bounds, base_pos, base_mat, rng, args.tol,
                                      viewer=None))
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            for _ in range(args.trials):
                if not viewer.is_running():
                    break
                results.append(run_trial(model, data, chain, actuator_ids, gripper_actuator,
                                          tip_site, bounds, base_pos, base_mat, rng, args.tol,
                                          viewer=viewer))
            while viewer.is_running():
                step_start = time.time()
                mujoco.mj_step(model, data)
                viewer.sync()
                dt = model.opt.timestep - (time.time() - step_start)
                if dt > 0:
                    time.sleep(dt)

    passed = sum(results)
    print("summary: %d/%d trials passed" % (passed, len(results)))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
