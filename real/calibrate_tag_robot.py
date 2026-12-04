"""Fit the camera->base transform and the rod arm's uncertain kinematics to the
contacts collected by real/collect_tag_calibration.py.

For capture n, with the board pose (R_n, t_n) from the tags and the touched
circle x_n in the board frame:
  circle in the camera  c_n = k (R_n x_n + t_n)
  circle in the base    b_n = R c_n + t
and the rod's face center, by forward kinematics on the joint angles, must
sit on it, with the rod's axis (tool +Z) along the board's inward normal
-R R_n z. Unknowns, by Levenberg-Marquardt on all captures:
  R, t            camera optical frame -> base frame
  k               tag scale (print scale, tag size): held at what the D435 depth
                  says (median depth / PnP z at the tag centers), so tag points
                  and depth points land on the same plane in the base frame --
                  rod_servo plans contacts on the depth wall. --k-fit fits it
                  instead (the contacts barely determine it: 5.8 vs 5.9 mm rms)
  dD, dL         corrections to D (wrist_flex axis -> servo A axis, 120 mm)
                  and L (servo A axis -> face, 75 mm)
  dB, dA          zero offsets: true joint angle = reading + offset
  d_lift, d_elbow, d_wflex
                  the same for shoulder_lift, elbow_flex, wrist_flex (group
                  "arm"); their lerobot zeros were found several degrees off.
                  shoulder_pan's is left out: the camera rotation absorbs it.
Angles are weighted --angle-weight m/rad against positions.

    conda activate lerobot
    python -m real.calibrate_tag_robot                 # fit, report, save
    python -m real.calibrate_tag_robot --fix kin       # camera + scale only
    python -m real.calibrate_tag_robot --fix len       # D and L held at the URDF's
    python -m real.calibrate_tag_robot --exclude 3 17  # drop bad captures
    python -m real.calibrate_tag_robot --min-tags 2    # only captures that saw both tags
    python -m real.calibrate_tag_robot --fix len       # as saved 2026-11-03
"""

import argparse
import copy
import json
import os

import numpy as np

from so101.ik import Chain, ROD_TIP_LINK, ROD_URDF, axis_angle_to_matrix

CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")
IN_PATH = os.path.join(CALIB_DIR, "tag_calibration_points.json")
OUT_PATH = os.path.join(CALIB_DIR, "tag_robot_calibration.json")

NAMES = ["rx", "ry", "rz", "tx", "ty", "tz", "log_k", "dD", "dL", "dB", "dA", "d_lift", "d_elbow", "d_wflex"]
GROUPS = {"cam": range(0, 6), "scale": [6], "kin": range(7, 14), "len": [7, 8], "zero": [9, 10],
          "arm": [11, 12, 13]}
B, A = 4, 5   # wrist_roll, rod_tilt in the chain's joint order
OFFSET_JOINTS = [(1, 11), (2, 12), (3, 13), (B, 9), (A, 10)]   # (chain joint, parameter)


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


def rotvec(w):
    a = np.linalg.norm(w)
    return np.eye(3) if a < 1e-12 else axis_angle_to_matrix(w / a, a)


class Model:
    def __init__(self, points, chain):
        self.chain = chain
        self.q = np.radians([p["q_deg"] for p in points])
        self.Rb = np.array([p["R_cam_board"] for p in points])
        self.tb = np.array([p["t_cam_board"] for p in points])
        self.x = np.array([p["circle_xyz_m"] for p in points])
        self.cam = np.einsum("nij,nj->ni", self.Rb, self.x) + self.tb    # k = 1
        self.normal = -self.Rb[:, :, 2]                                   # into the board, camera frame
        self.D0 = -self._joint("rod_tilt")["T"][2, 3]
        self.L0 = -self._joint("rod_tip_joint")["T"][2, 3]

    def _joint(self, name, chain=None):
        return next(j for j in (chain or self.chain).path if j["name"] == name)

    def chain_for(self, p):
        c = copy.deepcopy(self.chain)
        self._joint("rod_tilt", c)["T"][2, 3] = -(self.D0 + p[7])
        self._joint("rod_tip_joint", c)["T"][2, 3] = -(self.L0 + p[8])
        return c

    def predict(self, p, R0):
        """Per capture: FK face center and axis, and the circle and normal in the base frame."""
        R = R0 @ rotvec(p[0:3])
        c = self.chain_for(p)
        q = self.q.copy()
        for j, k in OFFSET_JOINTS:
            q[:, j] += p[k]
        T = np.array([c.fk(qi) for qi in q])
        circle = np.exp(p[6]) * self.cam @ R.T + p[3:6]
        return T[:, :3, 3], T[:, :3, 2], circle, self.normal @ R.T

    def residuals(self, p, R0, w_ang, idx=None):
        """(N, 6) per capture, raveled; idx keeps only those captures."""
        tip, z, circle, normal = self.predict(p, R0)
        r = np.hstack([tip - circle, w_ang * np.cross(z, normal)])
        return (r if idx is None else r[idx]).ravel()

    def D(self, p):
        """wrist_flex axis -> servo A axis along B's axis (gripper_link sits on B's axis)."""
        return -self._joint("wrist_roll")["T"][1, 3] + self.D0 + p[7]


def lm(f, p0, free, iters=200, eps=1e-7):
    """Levenberg-Marquardt over the free parameters; returns p, J (free columns), r."""
    p, lam = p0.copy(), 1e-3
    r = f(p)
    for _ in range(iters):
        J = np.zeros((len(r), len(free)))
        for col, k in enumerate(free):
            dp = p.copy()
            dp[k] += eps
            J[:, col] = (f(dp) - r) / eps
        H, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
            trial = p.copy()
            trial[free] += step
            r_trial = f(trial)
            if r_trial @ r_trial < r @ r:
                p, r, lam = trial, r_trial, lam / 3
                break
            lam *= 4
            if lam > 1e8:
                return p, J, r
        if np.max(np.abs(step)) < 1e-9:
            break
    return p, J, r


def fit(model, R0, t0, free, w_ang, idx=None, p0=None):
    if p0 is None:
        p0 = np.zeros(len(NAMES))
        p0[3:6] = t0
    return lm(lambda p: model.residuals(p, R0, w_ang, idx), p0, free)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="path", default=IN_PATH)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--fix", nargs="*", default=[], choices=sorted(GROUPS), help="parameter groups held at nominal")
    ap.add_argument("--exclude", nargs="*", type=int, default=[], help="capture indices to leave out")
    ap.add_argument("--min-tags", type=int, default=1, help="leave out captures that saw fewer board tags")
    ap.add_argument("--angle-weight", type=float, default=0.05, help="m per rad of axis misalignment")
    ap.add_argument("--k-fit", action="store_true",
                    help="fit the tag scale k too, instead of holding it at the D435 depth's "
                         "(rod_servo's contacts then land off the depth wall)")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    data = json.load(open(args.path))
    kept = [n for n, p in enumerate(data["points"]) if n not in set(args.exclude) and len(p["tags"]) >= args.min_tags]
    points = [data["points"][n] for n in kept]
    if len(points) < 8:
        raise SystemExit(f"only {len(points)} captures -- collect ~40 over several board poses first")
    chain = Chain(ROD_URDF, tip=ROD_TIP_LINK)
    model = Model(points, chain)
    free = [k for k in range(len(NAMES)) if not any(k in GROUPS[g] for g in args.fix)]

    # Start: Kabsch of the circles (k = 1) onto the nominal FK face centers.
    R0, t0 = kabsch(model.cam, np.array([chain.fk(q)[:3, 3] for q in model.q]))
    p0 = np.zeros(len(NAMES))
    p0[3:6] = t0
    if not args.k_fit:
        depth_k = [d["depth_m"] / d["pnp_z_m"] for pt in points for d in pt.get("tag_depth", {}).values()]
        if not depth_k:
            raise SystemExit("no tag depth in the captures to set k from -- pass --k-fit")
        p0[6] = np.log(np.median(depth_k))
        free = [k for k in free if k not in GROUPS["scale"]]
    p, J, r = fit(model, R0, None, free, args.angle_weight, p0=p0)
    tip, z, circle, normal = model.predict(p, R0)
    pos_err = np.linalg.norm(tip - circle, axis=1) * 1e3
    ang_err = np.degrees(np.arccos(np.clip(np.sum(z * normal, axis=1), -1, 1)))

    dof = max(1, len(r) - len(free))
    cov = np.linalg.pinv(J.T @ J) * (r @ r) / dof
    std = dict(zip([NAMES[k] for k in free], np.sqrt(np.diag(cov))))

    # Leave-one-out: refit without each capture, predict it.
    loo = []
    for n in range(len(points)):
        idx = np.delete(np.arange(len(points)), n)
        pn, _, _ = fit(model, R0, None, free, args.angle_weight, idx=idx, p0=p)
        tn, _, cn, _ = model.predict(pn, R0)
        loo.append(np.linalg.norm(tn[n] - cn[n]) * 1e3)
    loo = np.array(loo)

    print(f"{len(points)} captures, free: {' '.join(NAMES[k] for k in free)}")
    print(f"{'#':>3} {'circle':>7} {'tags':>6} {'B':>6} {'A':>6} {'pos mm':>7} {'LOO mm':>7} {'ang deg':>7}")
    for n, (pt, e, l, a) in enumerate(zip(points, pos_err, loo, ang_err)):
        flag = "  <--" if e > 3 * np.median(pos_err) and e > 2 else ""
        print(f"{kept[n]:3d} {pt['i']:3d},{pt['j']:<3d} {str(pt['tags']):>6} {pt['q_deg'][B]:6.1f} {pt['q_deg'][A]:6.1f} "
              f"{e:7.2f} {l:7.2f} {a:7.2f}{flag}")
    print(f"position rms {np.sqrt(np.mean(pos_err ** 2)):.2f} mm, max {pos_err.max():.2f}; "
          f"LOO rms {np.sqrt(np.mean(loo ** 2)):.2f} mm; axis rms {np.sqrt(np.mean(ang_err ** 2)):.2f} deg")

    k = float(np.exp(p[6]))
    ratios = [d["depth_m"] / (k * d["pnp_z_m"]) for pt in points for d in pt.get("tag_depth", {}).values()]
    print(f"\ntag scale k = {k:.4f} ± {std.get('log_k', 0) * k:.4f}  (effective tag size {k * data['board']['tag_size_m'] * 1e3:.2f} mm)")
    if ratios:
        print(f"  D435 depth / (k * PnP z) at tag centers: median {np.median(ratios):.4f}, "
              f"IQR {np.subtract(*np.percentile(ratios, [75, 25])):.4f}  (1.0 = agree)")
    print("kinematics (std):")
    print(f"  D = {model.D(p) * 1e3:.1f} mm (nominal 120.0, ±{std.get('dD', 0) * 1e3:.1f})"
          f"   L = {(model.L0 + p[8]) * 1e3:.1f} mm (nominal {model.L0 * 1e3:.1f}, ±{std.get('dL', 0) * 1e3:.1f})")
    offsets = {chain.names[j]: float(np.degrees(p[k])) for j, k in OFFSET_JOINTS}
    print("  zero offsets (true = reading + offset), deg: " + "  ".join(
        f"{chain.names[j]} {np.degrees(p[k]):+.2f} (±{np.degrees(std.get(NAMES[k], 0)):.2f})" for j, k in OFFSET_JOINTS))
    print("  as Homing_Offset changes (ticks, not applied): " + "  ".join(
        f"{chain.names[j]} {-round(p[k] * 4096 / (2 * np.pi)):+d}" for j, k in OFFSET_JOINTS))

    if args.no_save:
        return
    R = R0 @ rotvec(p[0:3])
    out = {
        "R": R.tolist(), "t": p[3:6].tolist(),
        "note": "base = R @ (k * camera point) + t; camera points from tag poses use tag_size_m below as given "
                "and are scaled by k (equivalently, use effective_tag_size_m and scale the board's geometry by k)",
        "tag_scale_k": k, "k_from": "fit" if args.k_fit else "depth",
        "tag_size_m": data["board"]["tag_size_m"],
        "effective_tag_size_m": k * data["board"]["tag_size_m"],
        "kinematics": {"D_m": model.D(p), "L_m": model.L0 + p[8],
                       "joint_zero_offsets_deg": offsets,
                       "note": "model joint angle = servo reading + offset (applied in software, not in the servos)",
                       "wrist_roll_zero_offset_deg": offsets["wrist_roll"],
                       "rod_tilt_zero_offset_deg": offsets["rod_tilt"]},
        "free": [NAMES[k] for k in free], "captures": len(points), "used": kept, "excluded": args.exclude,
        "min_tags": args.min_tags,
        "position_rms_mm": float(np.sqrt(np.mean(pos_err ** 2))), "loo_rms_mm": float(np.sqrt(np.mean(loo ** 2))),
        "axis_rms_deg": float(np.sqrt(np.mean(ang_err ** 2))),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {args.out}  (kinematic corrections are NOT applied to the URDF)")


if __name__ == "__main__":
    main()
