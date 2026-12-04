"""Print the SO-101 follower's current joint angles and end-effector position.

    conda activate lerobot
    python -m legacy.print_current_pose
"""

import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from so101.ik import Chain

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"


def main():
    robot = SO101Follower(SO101FollowerConfig(port=PORT, id=ROBOT_ID))
    robot.connect()
    try:
        obs = robot.get_observation()
        chain = Chain()
        q = np.radians([obs[f"{name}.pos"] for name in chain.names])
        print("current joint angles (deg):", np.degrees(q))
        print("current tip position:", chain.fk(q)[:3, 3])
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
