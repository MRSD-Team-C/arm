"""Drive the SO-101 MuJoCo model to a target position using so101/ik.py.

Requires: pip install mujoco

    python -m legacy.mujoco_ik_demo                     # viewer, default target
    python -m legacy.mujoco_ik_demo 0.20 0.05 0.15       # viewer, custom target (x y z, metres, base frame)
    python -m legacy.mujoco_ik_demo 0.20 0.05 0.15 --no-viewer
    python -m legacy.mujoco_ik_demo 0.20 0.05 0.15 --scene inverted   # arm hanging from an overhead mount

The x/y/z target is always in the arm's own base frame, so the same IK
solution applies regardless of which scene (table-mounted or inverted) is
loaded -- only the base's placement in the world differs between scenes.

The IK solution is computed once (from so101.ik.Chain/ik, matched against the
URDF used to derive scene.xml) and sent as a position-actuator setpoint; the
built-in PD position actuators then drive the simulated joints to it.
"""

import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101.ik import Chain, JOINT_NAMES, ik

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")   # legacy/models: the MuJoCo scenes
SCENES = {
    "table": os.path.join(MODELS, "scene.xml"),
    "inverted": os.path.join(MODELS, "scene_inverted.xml"),
}
DEFAULT_TARGET = (0.20, 0.05, 0.15)


def solve(target):
    chain = Chain()
    q, converged, err = ik(chain, target)
    if not converged:
        print("warning: IK did not fully converge, residual error %.4f m" % err)
    return dict(zip(chain.names, q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", nargs="*", type=float, help="x y z target position (metres)")
    parser.add_argument("--no-viewer", action="store_true", help="run headless")
    parser.add_argument("--seconds", type=float, default=5.0, help="sim duration in headless mode")
    parser.add_argument("--scene", choices=sorted(SCENES), default="table",
                         help="table = base sitting on the table (default); "
                              "inverted = base mounted overhead, arm hanging down")
    args = parser.parse_args()

    target = args.target if len(args.target) == 3 else DEFAULT_TARGET
    joint_solution = solve(target)
    print("scene         : %s" % args.scene)
    print("target        : %s" % (target,))
    print("joint solution (rad): %s" % joint_solution)

    model = mujoco.MjModel.from_xml_path(SCENES[args.scene])
    data = mujoco.MjData(model)

    for name, angle in joint_solution.items():
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[actuator_id] = angle

    tip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    def report():
        pos = data.site_xpos[tip_site]
        print("sim tip position: %s (target %s)" % (np.round(pos, 4), np.round(target, 4)))

    if args.no_viewer:
        steps = int(args.seconds / model.opt.timestep)
        for _ in range(steps):
            mujoco.mj_step(model, data)
        report()
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        last_report = time.time()
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            if step_start - last_report > 1.0:
                report()
                last_report = step_start
            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
