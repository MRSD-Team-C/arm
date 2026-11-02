"""Record the rod arm's current joint positions as the home pose that the
real/ scripts move to at startup (calibration/home_pose.json).

Servo readings in degrees, keyed by lerobot motor name ("gripper.pos" is
servo A, rod_tilt, in degrees on the rod arm -- SO101RodFollower). The torque
is not turned on: pose the arm by hand first (keep wrist_roll near -90 deg,
inside its [-95, +5] working range), then:

    conda activate lerobot
    python -m real.save_home_pose

The file is marked "arm": "rod" (real.rod_servo won't use a home saved on the
old gripper arm); the old one is kept as home_pose.json.bak the first time.
"""

import json
import os
import shutil

import numpy as np

from lerobot.robots.so_follower import SO101FollowerConfig

from real.home_pose import HOME_PATH, save_home
from real.rod_follower import SO101RodFollower, motor
from so101.ik import Chain, ROD_TIP_LINK, ROD_URDF

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"


def main():
    chain = Chain(ROD_URDF, tip=ROD_TIP_LINK)
    robot = SO101RodFollower(SO101FollowerConfig(port=PORT, id=ROBOT_ID))
    robot.bus.connect()        # no configure(): the torque stays as it is
    try:
        if not robot.bus.is_calibrated:
            raise SystemExit("motor calibration differs from the calibration file -- "
                             "run tools.write_wrist_ab_calibration")
        if os.path.exists(HOME_PATH) and not os.path.exists(HOME_PATH + ".bak"):
            shutil.copy2(HOME_PATH, HOME_PATH + ".bak")
        home = save_home(robot)
        home["arm"] = "rod"          # real.rod_servo refuses a home saved on the old gripper arm
        with open(HOME_PATH, "w") as f:
            json.dump(home, f, indent=2)
        q = np.radians([home[f"{motor(j)}.pos"] for j in chain.names])
        print("saved home pose to", HOME_PATH)
        lo, hi = np.degrees(chain.lower), np.degrees(chain.upper)
        for j, v, a, b in zip(chain.names, np.degrees(q), lo, hi):
            print(f"  {j:14s} {v:8.2f} deg" + ("" if a <= v <= b else f"   (outside the URDF limits {a:.0f}..{b:.0f})"))
        T = chain.fk(q)
        print("home rod face center (base, m):", T[:3, 3].round(4), " rod axis:", T[:3, 2].round(3))
    finally:
        robot.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
