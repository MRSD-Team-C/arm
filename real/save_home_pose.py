"""Record the SO-101's current joint positions as the home pose that the
real/ scripts move to at startup (calibration/home_pose.json).

Pose the arm by hand first, then:

    conda activate lerobot
    python -m real.save_home_pose
"""

import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from real.home_pose import HOME_PATH, save_home
from so101.ik import Chain

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"


def main():
    robot = SO101Follower(SO101FollowerConfig(port=PORT, id=ROBOT_ID))
    robot.connect()
    try:
        home = save_home(robot)
        chain = Chain()
        q = np.radians([home[f"{name}.pos"] for name in chain.names])
        print("saved home pose to", HOME_PATH)
        for k, v in home.items():
            print(f"  {k:20s} {v:8.2f}")
        print("home tip position:", chain.fk(q)[:3, 3].round(4))
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
