"""Fit the rigid camera->robot-base transform from the point pairs collected
by collect_calibration_data.py, and save it for visual_servo.py.

Uses Kabsch/Umeyama: finds rotation R and translation t minimizing
sum ||robot_xyz - (R @ cam_xyz + t)||^2 over all captured points.

    conda activate lerobot
    python -m real.calibrate_transform
"""

import json
import os

import numpy as np

CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
IN_PATH = os.path.join(CALIB_DIR, "calibration_points.json")
OUT_PATH = os.path.join(CALIB_DIR, "camera_robot_calibration.json")


def kabsch(A, B):
    """Least-squares rigid transform (R, t) such that B ~= (R @ A.T).T + t."""
    centroid_A = A.mean(axis=0)
    centroid_B = B.mean(axis=0)
    A0, B0 = A - centroid_A, B - centroid_B
    H = A0.T @ B0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = centroid_B - R @ centroid_A
    return R, t


def main():
    with open(IN_PATH) as f:
        points = json.load(f)
    if len(points) < 6:
        raise SystemExit(
            f"only {len(points)} points in {IN_PATH} -- collect at least 6-8, "
            "spread out in 3D (not all on one plane), before calibrating"
        )

    cam = np.array([p["cam_xyz"] for p in points])
    robot = np.array([p["robot_xyz"] for p in points])

    R, t = kabsch(cam, robot)

    pred = (R @ cam.T).T + t
    err = np.linalg.norm(pred - robot, axis=1)
    print(f"{len(points)} points -- per-point error (m):")
    for i, e in enumerate(err):
        print(f"  [{i}] {e:.4f}")
    print(f"mean={err.mean():.4f}  max={err.max():.4f}")
    if err.max() > 0.02:
        print("WARNING: max error > 2cm -- check for a bad capture (misread circle, "
              "arm not actually touching it) or points that are too close/coplanar.")

    with open(OUT_PATH, "w") as f:
        json.dump({"R": R.tolist(), "t": t.tolist()}, f, indent=2)
    print(f"saved transform to {OUT_PATH}")


if __name__ == "__main__":
    main()
