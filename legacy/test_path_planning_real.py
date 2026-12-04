"""Real-robot test of path_planning.plan_touch(): back off then approach a
target position, driving the physical SO-101 through the planned arm
trajectory. Gripper is left untouched throughout (no grasping).

    conda activate lerobot
    python -m legacy.test_path_planning_real 0.20 0.0 0.12
"""

import sys
import time

import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from so101.ik import Chain
from legacy.path_planning import plan_touch

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"

STEP_DELAY = 0.05   # seconds between waypoints (~20 Hz)
MAX_STEP_DEG = 3.0  # hard per-motor cap per send_action call, for safety


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: python -m legacy.test_path_planning_real x y z   (meters, base frame)")
    target = np.array([float(a) for a in sys.argv[1:4]])

    chain = Chain()

    robot = SO101Follower(SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        max_relative_target=dict.fromkeys(chain.names, MAX_STEP_DEG),
    ))
    robot.connect()

    try:
        obs = robot.get_observation()
        q_start = np.array([np.radians(obs[f"{name}.pos"]) for name in chain.names])
        print("start (deg):", np.degrees(q_start))

        plan = plan_touch(chain, q_start, target)
        print(f"converged={plan['converged']} error={plan['error']:.4f} m, "
              f"{len(plan['waypoints'])} waypoints")
        if not plan["converged"]:
            print("touch pose IK did not converge -- not sending anything to the arm.")
            return

        # Drive through the back-off + approach trajectory. Gripper untouched.
        for q in plan["waypoints"]:
            action = {f"{name}.pos": float(np.degrees(v)) for name, v in zip(chain.names, q)}
            robot.send_action(action)
            time.sleep(STEP_DELAY)

        tip = chain.fk(plan["q_touch"])[:3, 3]
        print(f"reached tip position: {tip}, requested target: {target}")
        input("Holding position -- press ENTER to release torque and disconnect...")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
