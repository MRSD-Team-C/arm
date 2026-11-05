"""Print the shoulder joints' angles live, with the range seen since the start:
read-only (no torque change, no writes), so the arm stays as it is -- limp, or
holding. The motor bus takes one program at a time: not while rod_servo,
hover_test or the calibration collector runs.

Servo readings (deg, lerobot's calibration) and the model's angles (+ the
calibration's zero offsets, as rod_servo plans with them).

    conda activate lerobot
    python -m tools.watch_shoulder            # Ctrl-C to stop
    python -m tools.watch_shoulder --all      # every joint
"""

import argparse
import sys
import time

import numpy as np

from real.rod_common import CALIB_PATH, PORT, Calibration, make_robot
from real.rod_follower import motor

SHOULDER = ("shoulder_pan", "shoulder_lift")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--hz", type=float, default=10.0, help="readings per second")
    ap.add_argument("--all", action="store_true", help="every joint, not only the shoulder")
    args = ap.parse_args()

    chain, off, _, _ = Calibration(CALIB_PATH).chain()
    joints = list(chain.names) if args.all else list(SHOULDER)
    off_deg = {j: np.degrees(off[chain.names.index(j)]) for j in joints}
    robot = make_robot(args.port)
    robot.bus.connect()
    lo, hi = {j: np.inf for j in joints}, {j: -np.inf for j in joints}
    print("reading deg (model = reading + zero offset)  [min .. max since start]   Ctrl-C to stop")
    try:
        while True:
            pos = robot.bus.sync_read("Present_Position")
            parts = []
            for j in joints:
                r = pos[motor(j)]
                lo[j], hi[j] = min(lo[j], r), max(hi[j], r)
                model = f" (model {r + off_deg[j]:+7.1f})" if off_deg[j] else ""
                parts.append(f"{j} {r:+7.1f}{model} [{lo[j]:+.1f} .. {hi[j]:+.1f}]")
            sys.stdout.write("\r" + "   ".join(parts) + "  ")
            sys.stdout.flush()
            time.sleep(1.0 / args.hz)
    except KeyboardInterrupt:
        print("\n" + "\n".join(f"{j}: {lo[j]:+.1f} .. {hi[j]:+.1f} deg (span {hi[j] - lo[j]:.1f})" for j in joints))
    finally:
        robot.bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
