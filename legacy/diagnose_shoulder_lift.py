"""Bounded stress test for shoulder_lift (and elbow_flex for comparison):
command a modest step-by-step lift while polling Present_Load /
Present_Current / Moving each step, to tell a real torque/stall problem
apart from a communication or software issue.

Only runs a fixed, small number of steps regardless of outcome, so it can't
grind a genuinely stalled motor indefinitely.

    conda activate lerobot
    python -m legacy.diagnose_shoulder_lift
"""

import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"

STEP_DEG = 3.0
STEPS = 15
DWELL_S = 0.2


def read_status(bus, motor):
    return dict(
        pos=bus.read("Present_Position", motor, normalize=False),
        load=bus.read("Present_Load", motor, normalize=False),
        current=bus.read("Present_Current", motor, normalize=False),
        temp=bus.read("Present_Temperature", motor, normalize=False),
        moving=bus.read("Moving", motor, normalize=False),
    )


def main():
    robot = SO101Follower(SO101FollowerConfig(
        port=PORT,
        id=ROBOT_ID,
        max_relative_target={"shoulder_lift": STEP_DEG, "elbow_flex": STEP_DEG},
    ))
    robot.connect()

    obs = robot.get_observation()
    shoulder_deg = obs["shoulder_lift.pos"]
    elbow_deg = obs["elbow_flex.pos"]
    print(f"start: shoulder_lift={shoulder_deg:.2f} deg  elbow_flex={elbow_deg:.2f} deg")
    print("commanding shoulder_lift up (target = start + 40 deg), elbow_flex held...\n")

    target_shoulder = shoulder_deg + 40.0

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
                  f"current={s['current']:5d} temp={s['temp']:3d} moving={s['moving']}   |   "
                  f"elbow_flex: pos={e['pos']:5d} load={e['load']:6d} current={e['current']:5d}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
