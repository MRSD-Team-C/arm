"""SO-101 follower with the gripper replaced by servo A driving a straight rod
(models/so101_rod.urdf, joint rod_tilt).

lerobot still calls servo A (id 6) "gripper" -- the calibration file and the
leader keep that name -- but reads it on a 0-100 scale. SO101RodFollower reads
and commands it in degrees like the arm joints; its zero and limits come from
tools/write_wrist_ab_calibration.py. The driver's 50 % torque cap on it stays.

read_q / action convert between URDF joint names (radians) and lerobot motor
names (degrees):

    robot = SO101RodFollower(SO101FollowerConfig(port=PORT, id=ROBOT_ID))
    robot.connect()
    q = read_q(robot, chain.names)
    robot.send_action(action(chain.names, q_target))
"""

import numpy as np

from lerobot.motors import Motor, MotorNormMode
from lerobot.robots.so_follower import SO101Follower

MOTOR_OF = {"rod_tilt": "gripper"}


class SO101RodFollower(SO101Follower):
    def __init__(self, config):
        super().__init__(config)
        self.bus.motors["gripper"] = Motor(6, "sts3215", MotorNormMode.DEGREES)


def motor(joint):
    return MOTOR_OF.get(joint, joint)


def read_q(robot, joints):
    """Joint angles (rad) in `joints` order."""
    obs = robot.get_observation()
    return np.radians([obs[f"{motor(j)}.pos"] for j in joints])


def action(joints, q):
    """send_action dict for joint angles q (rad) in `joints` order."""
    return {f"{motor(j)}.pos": float(np.degrees(v)) for j, v in zip(joints, q)}
