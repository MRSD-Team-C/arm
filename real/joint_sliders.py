"""Joint sliders for the rod arm (models/so101_rod.urdf): drag a slider and
the stick-figure arm on screen and the real arm move together.

  blue    slider target          orange  measured real arm
  red     tool +Z at the tip     gray    base axes (x red, y green, z blue)

The sliders start at the arm's measured pose (clamped into the URDF limits).
Each tick the command moves toward the sliders by at most --step-deg per
joint, and a joint that lags more than MAX_LAG_DEG behind its command stops
advancing. Drag the view to rotate it, scroll to zoom. "Flip" draws base +z
down, as on the overhead mount. Closing the window leaves the torque on, so
the arm holds its pose (--release-on-exit to let it go limp).

    conda activate lerobot
    python -m real.joint_sliders
    python -m real.joint_sliders --sim      # screen only, no robot
"""

import argparse
import tkinter as tk

import numpy as np

from so101.ik import Chain, ROD_TIP_LINK, ROD_URDF

PORT = "/dev/ttyACM0"
ROBOT_ID = "my_awesome_follower_arm"

TICK_MS = 33
MAX_LAG_DEG = 8.0
LABELS = {"wrist_roll": "wrist_roll (B)", "rod_tilt": "rod_tilt (A)"}
CANVAS = 640


class View:
    """Orthographic projection of base-frame points onto the canvas."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.yaw, self.pitch, self.scale = np.radians(-60.0), np.radians(20.0), 700.0
        self.flip = tk.BooleanVar(value=True)
        self._drag = None
        canvas.bind("<ButtonPress-1>", lambda e: setattr(self, "_drag", (e.x, e.y)))
        canvas.bind("<B1-Motion>", self._on_drag)
        canvas.bind("<Button-4>", lambda e: self._zoom(1.1))
        canvas.bind("<Button-5>", lambda e: self._zoom(1 / 1.1))
        canvas.bind("<MouseWheel>", lambda e: self._zoom(1.1 if e.delta > 0 else 1 / 1.1))

    def _on_drag(self, e):
        x0, y0 = self._drag
        self.yaw -= (e.x - x0) * 0.01
        self.pitch = np.clip(self.pitch + (e.y - y0) * 0.01, -1.5, 1.5)
        self._drag = (e.x, e.y)

    def _zoom(self, k):
        self.scale *= k

    def project(self, pts):
        pts = np.atleast_2d(pts)
        if self.flip.get():
            pts = pts * [1, -1, -1]  # 180 deg about base x
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        x = cy * pts[:, 0] - sy * pts[:, 1]
        y = sy * pts[:, 0] + cy * pts[:, 1]
        z = cp * pts[:, 2] + sp * y
        base_y = CANVAS * (0.25 if self.flip.get() else 0.75)  # leave room for the arm below/above the base
        return np.c_[CANVAS / 2 + self.scale * x, base_y - self.scale * z]

    def line(self, pts, color, width=2, dash=None):
        xy = self.project(pts)
        self.canvas.create_line(*xy.ravel().tolist(), fill=color, width=width, dash=dash, capstyle=tk.ROUND)

    def dots(self, pts, color, r=4):
        for x, y in self.project(pts):
            self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline="")


def arm_points(chain, q):
    """Polyline base -> joint origins -> tip, and the tip frame."""
    T, _, origins = chain.fk(q, frames=True)
    return np.vstack([np.zeros(3), origins, T[:3, 3]]), T


def draw_arm(view, chain, q, color, width):
    pts, T = arm_points(chain, q)
    view.line(pts[:-2], color, width)
    view.line(pts[-3:-1], color, width + 1)       # bracket: B's output to servo A
    view.line(pts[-2:], color, width + 4)         # rod
    view.dots(pts[1:-1], color)
    view.line([T[:3, 3], T[:3, 3] + 0.04 * T[:3, 2]], "#d62728", 2)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="no robot: drive the screen arm only")
    ap.add_argument("--step-deg", type=float, default=1.0, help="max command change per joint per tick (~30 Hz)")
    ap.add_argument("--release-on-exit", action="store_true", help="disable torque when the window closes")
    args = ap.parse_args()

    chain = Chain(ROD_URDF, tip=ROD_TIP_LINK)
    lo, hi = np.degrees(chain.lower), np.degrees(chain.upper)

    robot = None
    if not args.sim:
        from lerobot.robots.so_follower import SO101FollowerConfig
        from real.rod_follower import SO101RodFollower, action, motor, read_q
        robot = SO101RodFollower(SO101FollowerConfig(
            port=PORT, id=ROBOT_ID,
            max_relative_target={motor(j): args.step_deg + MAX_LAG_DEG for j in chain.names},
            disable_torque_on_disconnect=args.release_on_exit,
        ))
        # Check before robot.connect(), which turns the torque on: a joint outside
        # the URDF limits (wrist_roll turns freely by hand) would be driven back
        # the servo's way round, which can wind up the cables.
        robot.bus.connect()
        if not robot.bus.is_calibrated:
            robot.bus.disconnect(disable_torque=False)
            raise SystemExit("motor calibration differs from the calibration file -- run tools.write_wrist_ab_calibration")
        pos = robot.bus.sync_read("Present_Position")
        q_meas = np.array([pos[motor(j)] for j in chain.names])
        outside = [f"  {j}: {q:.1f} deg, limits {lo[i]:.1f}..{hi[i]:.1f}"
                   for i, (j, q) in enumerate(zip(chain.names, q_meas)) if not lo[i] - 0.5 <= q <= hi[i] + 0.5]
        if outside:
            robot.bus.disconnect(disable_torque=False)
            raise SystemExit("outside the URDF limits -- move by hand into range first (torque off):\n" + "\n".join(outside))
        robot.configure()
    else:
        q_meas = np.zeros(chain.dof)
    start = np.clip(q_meas, lo, hi)
    cmd = q_meas.copy()

    root = tk.Tk()
    root.title("SO-101 rod arm: joint sliders" + (" (sim)" if args.sim else ""))
    canvas = tk.Canvas(root, width=CANVAS, height=CANVAS, bg="white")
    canvas.grid(row=0, column=0, rowspan=3)
    view = View(canvas)

    panel = tk.Frame(root)
    panel.grid(row=0, column=1, sticky="n", padx=8, pady=8)
    sliders = []
    for i, name in enumerate(chain.names):
        s = tk.Scale(panel, label=LABELS.get(name, name), from_=lo[i], to=hi[i], resolution=0.5,
                     orient=tk.HORIZONTAL, length=320)
        s.set(start[i])
        s.pack(anchor="w")
        sliders.append(s)

    def sync():
        nonlocal cmd
        for s, v in zip(sliders, np.clip(q_meas, lo, hi)):
            s.set(v)
        cmd = q_meas.copy()

    buttons = tk.Frame(panel)
    buttons.pack(anchor="w", pady=6)
    tk.Button(buttons, text="Sync to robot", command=sync, state=tk.DISABLED if args.sim else tk.NORMAL).pack(side=tk.LEFT)
    tk.Checkbutton(buttons, text="Flip (base +z down)", variable=view.flip).pack(side=tk.LEFT, padx=6)
    status = tk.Label(panel, font=("Courier", 10), justify=tk.LEFT, anchor="w")
    status.pack(anchor="w")

    def tick():
        nonlocal cmd, q_meas
        target = np.array([s.get() for s in sliders], dtype=float)
        err = ""
        if robot is not None:
            try:
                q_meas = np.degrees(read_q(robot, chain.names))
                lagging = np.abs(cmd - q_meas) > MAX_LAG_DEG
                step = np.clip(target - cmd, -args.step_deg, args.step_deg)
                cmd = cmd + np.where(lagging & (np.sign(step) == np.sign(cmd - q_meas)), 0.0, step)
                robot.send_action(action(chain.names, np.radians(cmd)))
            except ConnectionError as e:
                err = f"\nbus error: {e}"[:120]
        else:
            q_meas = cmd = target

        canvas.delete("all")
        for axis, color in zip(np.eye(3), ("#e88", "#8c8", "#88e")):
            view.line([np.zeros(3), 0.05 * axis], color, 2)
        if robot is not None:
            draw_arm(view, chain, np.radians(q_meas), "#ff7f0e", 3)
        T = draw_arm(view, chain, np.radians(target), "#1f77b4", 2)

        Tm = chain.fk(np.radians(q_meas))
        rows = [f"{'joint':15s}{'target':>8s}{'real':>8s}"]
        rows += [f"{LABELS.get(n, n):15s}{t:8.1f}{m:8.1f}" for n, t, m in zip(chain.names, target, q_meas)]
        rows += ["", "real tip (m)   " + " ".join(f"{v:+.3f}" for v in Tm[:3, 3]),
                 "real tool +Z   " + " ".join(f"{v:+.2f}" for v in Tm[:3, 2])]
        if abs(target[5]) < 5 and abs(target[4]) < 10:
            rows.append("near singular: A ~ 0 and B ~ 0")
        status.config(text="\n".join(rows) + err)
        root.after(TICK_MS, tick)

    root.protocol("WM_DELETE_WINDOW", root.quit)
    root.after(TICK_MS, tick)
    try:
        root.mainloop()
    finally:
        if robot is not None:
            robot.disconnect()
            print("torque " + ("released" if args.release_on_exit else "left on: the arm holds its pose"))


if __name__ == "__main__":
    main()
