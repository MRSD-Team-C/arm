"""Saved initial ("home") pose for the real SO-101.

save_home_pose.py records the arm's current joint positions to
calibration/home_pose.json; the real/ scripts call move_to_home() at startup
so every run begins from the same configuration.
"""

import json
import os
import time

CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
HOME_PATH = os.path.join(CALIB_DIR, "home_pose.json")


def read_joints(robot):
    """Current motor positions as {"<motor>.pos": deg}, gripper included."""
    obs = robot.get_observation()
    return {k: float(v) for k, v in obs.items() if k.endswith(".pos")}


def save_home(robot, path=HOME_PATH):
    home = read_joints(robot)
    with open(path, "w") as f:
        json.dump(home, f, indent=2)
    return home


def load_home(path=HOME_PATH):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def move_to_home(robot, home=None, step_deg=2.0, step_delay=0.05, tol_deg=2.0, settle_s=3.0):
    """Step the arm to the saved home pose: the commanded pose moves at most step_deg
    per motor (gripper included) every step_delay s -- i.e. at most
    step_deg / step_delay deg/s -- then home is held until every motor is within
    tol_deg of it, or settle_s passes.

    The command advances from the previous command, not from the measured position:
    under gravity a loaded joint can sit a degree or two short of its goal, so
    "measured + step_deg" may never get it moving.

    Does nothing (with a warning) if no home pose has been saved yet.
    """
    home = home if home is not None else load_home()
    if home is None:
        print(f"no home pose at {HOME_PATH} -- run `python -m real.save_home_pose` first; "
              "starting from the current pose")
        return False

    reached = read_joints(robot)
    keys = [k for k in home if k in reached]
    cmd = {k: reached[k] for k in keys}
    print(f"moving to home pose ({step_deg:.1f} deg per {step_delay * 1000:.0f} ms)...")

    # The clipping is done here, so bypass max_relative_target (it is relative to the
    # measured position, and its per-motor dict may not cover the gripper).
    cap = robot.config.max_relative_target
    robot.config.max_relative_target = None
    try:
        while any(cmd[k] != home[k] for k in keys):
            cmd = {k: cmd[k] + max(-step_deg, min(step_deg, home[k] - cmd[k])) for k in keys}
            robot.send_action(cmd)
            time.sleep(step_delay)

        t_end = time.time() + settle_s
        while True:
            reached = read_joints(robot)
            errs = {k: abs(reached[k] - home[k]) for k in keys}
            if max(errs.values()) <= tol_deg or time.time() > t_end:
                break
            robot.send_action(home)
            time.sleep(step_delay)
    finally:
        robot.config.max_relative_target = cap

    off = {k: round(e, 1) for k, e in errs.items() if e > tol_deg}
    if off:
        print(f"WARNING: home pose not reached within {tol_deg} deg (error in deg): {off}")
    else:
        print(f"at home pose (max joint error {max(errs.values()):.1f} deg)")
    return True
