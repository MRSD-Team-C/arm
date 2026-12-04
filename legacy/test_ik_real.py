"""Minimal real-robot IK test: read the SO-101's current pose, solve IK for
a target position with so101/ik.py, and step there slowly on the real arm.

No path_planning.py / gripper logic involved -- this only exercises the IK
solver against real hardware.

    conda activate lerobot
    python -m legacy.test_ik_real 0.20 0.0 0.15
"""

import sys
import time

import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from so101.ik import Chain, ik

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"

STEPS = 60          # eased waypoints from current pose to target
STEP_DELAY = 0.05   # seconds between waypoints (~20 Hz)
MAX_STEP_DEG = 3.0  # hard per-motor cap per send_action call, for safety


def _ease(t):
    t = np.clip(t, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: python -m legacy.test_ik_real x y z   (meters, base frame)")
    target = np.array([float(a) for a in sys.argv[1:4]])

    chain = Chain()

    robot = SO101Follower(SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        max_relative_target=MAX_STEP_DEG,
    ))
    robot.connect()

    try:
        obs = robot.get_observation()
        q_start = np.array([np.radians(obs[f"{name}.pos"]) for name in chain.names])
        print("start (deg):", np.degrees(q_start))

        q_target, converged, error = ik(chain, target, q0=q_start)
        print(f"IK converged={converged} error={error:.4f} m")
        if not converged:
            print("IK did not converge -- not sending anything to the arm.")
            return

        for i in range(STEPS):
            q = q_start + (q_target - q_start) * _ease(i / (STEPS - 1))
            action = {f"{name}.pos": float(np.degrees(v)) for name, v in zip(chain.names, q)}
            robot.send_action(action)
            time.sleep(STEP_DELAY)

        tip = chain.fk(q_target)[:3, 3]
        print(f"commanded tip position: {tip}, requested target: {target}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
