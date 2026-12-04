"""Try new P/I/D gains on shoulder_lift and elbow_flex only (the two joints
that stalled short of their target), then re-run the same lift stress test
as diagnose_shoulder_lift.py to see if the steady-state droop is gone.

This writes the gains directly to those two motors' registers -- it does
NOT touch the SO101FollowerConfig defaults, so other joints are unaffected
and nothing here is a permanent change (gains reset to config defaults on
the next normal connect() unless you bake them into the config).

    conda activate lerobot
    python -m legacy.tune_shoulder_elbow_pid --p 24 --i 6
"""

import argparse
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"
MOTORS = ("shoulder_lift", "elbow_flex")

STEPS = 15
STEP_DEG = 3.0
DWELL_S = 0.2


def read_status(bus, motor):
    return dict(
        pos=bus.read("Present_Position", motor, normalize=False),
        load=bus.read("Present_Load", motor, normalize=False),
        current=bus.read("Present_Current", motor, normalize=False),
        moving=bus.read("Moving", motor, normalize=False),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--p", type=int, default=24, help="P_Coefficient for shoulder_lift/elbow_flex")
    p.add_argument("--i", type=int, default=6, help="I_Coefficient for shoulder_lift/elbow_flex")
    p.add_argument("--d", type=int, default=32, help="D_Coefficient for shoulder_lift/elbow_flex")
    args = p.parse_args()

    robot = SO101Follower(SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        max_relative_target=dict.fromkeys(MOTORS, STEP_DEG),
    ))
    robot.connect()

    print(f"overriding P={args.p} I={args.i} D={args.d} on {MOTORS}")
    with robot.bus.torque_disabled():
        for motor in MOTORS:
            robot.bus.write("P_Coefficient", motor, args.p)
            robot.bus.write("I_Coefficient", motor, args.i)
            robot.bus.write("D_Coefficient", motor, args.d)

    obs = robot.get_observation()
    shoulder_deg = obs["shoulder_lift.pos"]
    elbow_deg = obs["elbow_flex.pos"]
    target_shoulder = shoulder_deg + 40.0
    print(f"start: shoulder_lift={shoulder_deg:.2f}  elbow_flex={elbow_deg:.2f}")
    print(f"commanding shoulder_lift up to {target_shoulder:.2f}, elbow_flex held...\n")

    try:
        for i in range(STEPS):
            robot.send_action({
                "shoulder_lift.pos": target_shoulder,
                "elbow_flex.pos": elbow_deg,
            })
            time.sleep(DWELL_S)

            s = read_status(robot.bus, "shoulder_lift")
            e = read_status(robot.bus, "elbow_flex")
            print(f"[{i:2d}] shoulder_lift: pos={s['pos']:5d} load={s['load']:6d} "
                  f"current={s['current']:5d} moving={s['moving']}   |   "
                  f"elbow_flex: pos={e['pos']:5d} load={e['load']:6d} current={e['current']:5d}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
