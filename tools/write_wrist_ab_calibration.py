"""Write the redesigned wrist's zero and limits to servos B (wrist_roll, id 5)
and A (the old gripper servo, id 6), and to the follower's lerobot calibration
file (the one lerobot loads, and the backup in calibration/lerobot), so
lerobot reads both in degrees with 0 at the zero pose.

The zero pose is calibration/ab_zero.json: each servo's encoder position
("actual", independent of Homing_Offset) recorded there. Homing_Offset =
actual - 2047 makes the servo read 2047 at that pose, and limits symmetric
about 2047 keep lerobot's DEGREES zero (the middle of range_min..range_max)
on it. B's limits are the whole turn (0..4094, +-179.96 deg), for teleop to copy
the leader's roll; the VS keeps B in [-95, +5] deg by the URDF.

Only servos 5 and 6 are touched; torque stays off. Without --write this only
prints the plan.

    conda activate lerobot
    python -m tools.write_wrist_ab_calibration            # dry run
    python -m tools.write_wrist_ab_calibration --write
"""

import argparse
import json
import os

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

from real.rod_common import ARM_PORT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZERO_PATH = os.path.join(ROOT, "calibration", "ab_zero.json")
ROBOT_ID = "my_awesome_follower_arm"
# lerobot loads the first; the second is the repo's backup copy
CALIB_FILES = [os.path.join(HF_LEROBOT_CALIBRATION, "robots", "so_follower", f"{ROBOT_ID}.json"),
               os.path.join(ROOT, "calibration", "lerobot", f"{ROBOT_ID}.json")]

CENTER = 2047                                   # lerobot's half-turn homing position
LIMIT_DEG = {"wrist_roll": 180.0, "gripper": 85.0}  # symmetric hardware limits (A's hard stops: +-86.6)


def plan():
    zero = json.load(open(ZERO_PATH))
    out = {}
    for motor, lim in LIMIT_DEG.items():
        half = min(round(lim * 4096 / 360), CENTER)  # B: the whole turn, 0..4094
        out[motor] = {"homing_offset": zero[motor]["actual"] - CENTER,
                      "range_min": CENTER - half, "range_max": CENTER + half}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write to the servos and the calibration file")
    args = ap.parse_args()

    if not os.path.exists(ARM_PORT):  # never another arm's ttyACM0 (the leader's, on the laptop)
        raise SystemExit(f"no follower arm at {ARM_PORT}")
    new = plan()
    calib = json.load(open(CALIB_FILES[0]))
    bus = FeetechMotorsBus(port=ARM_PORT, motors={m: Motor(calib[m]["id"], "sts3215", MotorNormMode.DEGREES) for m in new})
    bus.connect(handshake=False)
    try:
        for m, v in new.items():
            print(f"{m} (id {calib[m]['id']}): torque {bus.read('Torque_Enable', m, normalize=False)}  "
                  f"Homing_Offset {bus.read('Homing_Offset', m, normalize=False)} -> {v['homing_offset']}  "
                  f"limits {bus.read('Min_Position_Limit', m, normalize=False)}..{bus.read('Max_Position_Limit', m, normalize=False)}"
                  f" -> {v['range_min']}..{v['range_max']}")
        if not args.write:
            print("dry run: nothing written (pass --write)")
            return

        bus.disable_torque(list(new))  # also unlocks the EEPROM
        for m, v in new.items():
            bus.write("Homing_Offset", m, v["homing_offset"], normalize=False)
            bus.write("Min_Position_Limit", m, v["range_min"], normalize=False)
            bus.write("Max_Position_Limit", m, v["range_max"], normalize=False)
        for m, v in new.items():
            got = {k: bus.read(r, m, normalize=False) for k, r in
                   (("homing_offset", "Homing_Offset"), ("range_min", "Min_Position_Limit"), ("range_max", "Max_Position_Limit"))}
            if got != v:
                raise RuntimeError(f"{m}: read back {got}, expected {v}")
            calib[m].update(v)
            pos = bus.read("Present_Position", m, normalize=False)
            print(f"{m}: written and verified; now at {pos} = {(pos - CENTER) * 360 / 4095:+.1f} deg")
        for path in CALIB_FILES:
            with open(path, "w") as f:
                json.dump(calib, f, indent=4)
            print(f"updated {path}")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
