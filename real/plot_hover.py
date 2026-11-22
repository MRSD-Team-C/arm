"""Plots of a wall_hover log (--log DIR -> hover-<time>.jsonl), above all of a --dry-run flight:
the pilot holds the drone at the wall in Position mode, wall_hover computes its commands and
sends PX4 nothing. PX4's position (LOCAL_POSITION_NED) is then the reference the camera's
measurements are checked against.

  1  camera vs PX4: how far the vehicle moved along the wall frame (fwd = into the wall, right,
     down), measured twice -- by PX4's estimate and by the camera (the change of its offset from
     the hold point). They agree if the vision, the frames (camera -> body -> NED) and the signs
     are right.
  2  the same as a scatter: slope ~1 (scale and sign), the residual (what the two disagree by:
     vision noise, VIO drift, attitude / timing).
  3  the hold point in NED, as the camera places it (PX4 position - camera offset): it stays put
     while the vehicle moves around it. Its spread is the vision's noise: the hold accuracy
     the control can reach at best.
  4  what if it had been flying (dry runs only): the controller replayed on the log, the vehicle
     moved by an assumed PX4 position loop (velocity = MPC_XY_P x (setpoint - position), first-
     order lag --px4-tau) on top of the motion recorded. The offset from the hold point as
     flown (Position mode, the pilot) and as predicted with wall_hover. A model: check it against
     PX4 SITL before believing the numbers.

    python -m real.plot_hover logs/hover-20261122-150000.jsonl          # -> <log>.png
    python -m real.plot_hover LOG --session 2 --out plot.png --px4-tau 0.8
    python -m real.plot_hover --demo DIR    # a simulated dry-run flight -> DIR/hover-demo.jsonl, and its plot
"""

import argparse
import copy
import json
import math
import os
from collections import deque

import numpy as np

from real.wall_hover import (PX4_POS_P, R_BODY_CAM_FORWARD, HoverController, HoverParams, log_header,
                             log_record, rot_ned_body)

AXES = ("fwd (into the wall)", "right", "down")
C_PX4, C_CAM, C_PRED, C_GOAL = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"   # blue, orange, aqua, violet
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(path):
    header, recs = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("header"):
                header = r
            else:
                recs.append(r)
    return header, recs


def sessions(recs):
    """{session: records while it was active (ctl logged)}."""
    out = {}
    for r in recs:
        if r.get("ctl") is not None and r.get("session") is not None:
            out.setdefault(r["session"], []).append(r)
    return out


def _arr(rs, f):
    return np.array([[np.nan if x is None else x for x in f(r)] for r in rs], dtype=float)


def frame_series(rs):
    """t, PX4 position at the frame (N x 3, NED), the camera's offset from the hold point (N x 3, fwd /
    right / down), the wall basis (3 x 3, rows fwd / right / down, the session's mean)."""
    t = np.array([r["t"] for r in rs])
    pos = _arr(rs, lambda r: r["ctl"]["pos_f"])
    off = _arr(rs, lambda r: r["ctl"]["off"])
    B = np.array([np.nanmean(_arr(rs, lambda r: r["ctl"][k]), axis=0) for k in ("fwd", "right", "down")])
    u, _, vt = np.linalg.svd(B)   # nearest orthonormal basis
    return t, pos, off, u @ vt


# ------------------------------------------------------------ the counterfactual


def replay(header, recs, tau=0.5, v_max=1.0):
    """The controller re-run on the log's measurements, with the vehicle displaced by delta: what an
    assumed PX4 position loop would have added to the motion recorded, had the setpoints been flown
    (dt: between records; delta_v -> MPC_XY_P * (setpoint - position) with lag tau). The measurements
    are shifted to what the camera would have seen from there (a translation; the attitude as flown).
    Returns {t: offset from the hold point (fwd, right, down)} for the records the replay was active."""
    params = HoverParams(**{k: v for k, v in header["params"].items() if k in HoverParams.__dataclass_fields__})
    ctl = HoverController(params, log=lambda s: None)
    delta, vel = np.zeros(3), np.zeros(3)
    mode, t_prev, out = None, None, {}
    for r in recs:
        t, m, att = r["t"], r.get("m"), r.get("att")
        p_real = (r["ctl"] or {}).get("pos_f") or r.get("pos")
        if m is None or att is None or p_real is None:
            continue
        if t_prev is not None:
            dt = min(max(t - t_prev, 0.0), 0.2)
            v_cmd = np.zeros(3)
            if mode == "OFFBOARD" and ctl.setpoint is not None:
                v_cmd = PX4_POS_P * (ctl.setpoint[0] - p_v)
                n = np.linalg.norm(v_cmd)
                if n > v_max:
                    v_cmd *= v_max / n
            vel += (v_cmd - vel) * min(1.0, dt / max(tau, 1e-3))
            delta = delta + vel * dt
        t_prev = t
        p_v = np.asarray(p_real, float) + delta
        r_nc = rot_ned_body(*att) @ R_BODY_CAM_FORWARD
        dc = r_nc.T @ delta   # the virtual camera displacement, camera frame
        mv = copy.deepcopy(m)
        try:
            if mv.get("tag_cam") is not None:
                mv["tag_cam"] = (np.asarray(mv["tag_cam"], float) - dc).tolist()
            if mv.get("d") is not None and mv.get("n_cam") is not None:
                mv["d"] = float(mv["d"]) + float(np.asarray(mv["n_cam"], float) @ dc)
                if mv.get("ahead"):
                    mv["ahead"] = mv["d"]
        except (TypeError, ValueError):
            pass   # garbage: the controller rejects it as it did
        veh = dict(pos=p_v, att=tuple(att), mode=mode or "POSCTL", armed=True, in_air=True, pos_at=lambda _t: p_v)
        ctl.update(t, mv, veh)
        if ctl.want_mode is not None and ctl.want_mode != mode:   # PX4 "obeys" at once (as in --dry-run)
            mode = ctl.want_mode
        if ctl.state == "off":
            mode = None
        if ctl.state == "active" and ctl.dbg is not None:
            out[t] = [np.nan if x is None else x for x in ctl.dbg["off"]]
    return out


# ------------------------------------------------------------ plots


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def _fit(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5 or np.ptp(x) < 1e-6:
        return None
    a, b = np.polyfit(x, y, 1)
    res = y - x
    r2 = 1 - np.sum((y - (a * x + b)) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    return a, b, r2, float(np.sqrt(np.mean((res - res.mean()) ** 2)))


def plot(header, recs, session=None, out="hover.png", tau=0.5, title=None):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # nan-means of axes never measured
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ss = sessions(recs)
    if not ss:
        raise SystemExit("no active hover in this log (nothing with control internals: an older log?)")
    sid = session if session is not None else max(ss, key=lambda k: len(ss[k]))
    rs = ss[sid]
    t, pos, off, B = frame_series(rs)
    t0 = t[0]
    tt = t - t0
    dry = bool(header and header.get("dry"))
    disp = (pos - pos[0]) @ B.T                     # PX4: moved along fwd / right / down since the start
    i0 = [int(np.argmax(np.isfinite(off[:, k]))) for k in range(3)]
    cam = np.stack([off[:, k] - off[i0[k], k] for k in range(3)], 1)   # the camera: its offset's change
    disp0 = np.stack([disp[:, k] - disp[i0[k], k] for k in range(3)], 1)
    goal = pos @ B.T - off                           # the hold point in NED, wall axes (pos - offset)
    g_ref = np.nanmedian(goal, axis=0)

    rows = 4 if dry and header else 3
    fig, axs = plt.subplots(rows, 3, figsize=(15, 3.3 * rows + 0.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    mm = 1e3
    for k in range(3):
        # 1: camera vs PX4
        ax = axs[0, k]
        _style(ax)
        ax.plot(tt, disp0[:, k] * mm, color=C_PX4, lw=1.6, label="PX4 position (EKF)")
        ax.plot(tt, cam[:, k] * mm, color=C_CAM, lw=1.2, alpha=0.9, label="camera (tag + depth)")
        ax.set_title(f"moved along {AXES[k]}", fontsize=10, color=INK, loc="left")
        ax.set_ylabel("mm", color=INK2, fontsize=9)
        # 2: scatter
        ax = axs[1, k]
        _style(ax)
        x, y = disp0[:, k] * mm, cam[:, k] * mm
        ax.scatter(x, y, s=8, color=C_CAM, alpha=0.35, linewidths=0)
        f = _fit(x / mm, y / mm)
        lim = max(np.nanmax(np.abs(np.r_[x, y])) * 1.05 if np.any(np.isfinite(y)) else 0.0, 5.0)
        ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=1, ls="--", label="y = x")
        if f:
            a, b, r2, rms = f
            ax.plot([-lim, lim], [a * -lim + b * mm, a * lim + b * mm], color=C_PX4, lw=1.6,
                    label=f"fit: slope {a:.2f}, R² {r2:.2f}")
            ax.text(0.02, 0.97, f"slope {a:.2f}   R² {r2:.2f}\nresidual rms {rms * mm:.1f} mm",
                    transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("PX4: moved (mm)", color=INK2, fontsize=9)
        ax.set_ylabel("camera: moved (mm)", color=INK2, fontsize=9)
        ax.set_title(f"{AXES[k]}: camera vs PX4", fontsize=10, color=INK, loc="left")
        # 3: the hold point stays put
        ax = axs[2, k]
        _style(ax)
        ax.plot(tt, (pos @ B.T)[:, k] * mm - g_ref[k] * mm, color=C_PX4, lw=1.6, label="vehicle (PX4)")
        ax.plot(tt, (goal[:, k] - g_ref[k]) * mm, color=C_GOAL, lw=1.4, label="hold point, by the camera")
        sd = np.nanstd(goal[:, k]) * mm
        ax.set_title(f"{AXES[k]}: hold point (spread {sd:.1f} mm)", fontsize=10, color=INK, loc="left")
        ax.set_ylabel("mm (NED, from the hold point)", color=INK2, fontsize=9)
    stats = {}
    if rows == 4:
        pred = replay(header, recs, tau=tau)
        tp = np.array([x for x in pred if t[0] <= x <= t[-1]])
        P = np.array([pred[x] for x in tp]) if len(tp) else np.zeros((0, 3))
        settle_s = min(10.0, tt[-1] / 2)   # the rms from 10 s after the click (past the approach)
        settle = t0 + settle_s
        for k in range(3):
            ax = axs[3, k]
            _style(ax)
            ok_a = tt >= settle_s
            ok_p = tp >= settle
            rms_a = float(np.sqrt(np.nanmean(off[ok_a, k] ** 2))) * mm
            rms_p = float(np.sqrt(np.nanmean(P[ok_p, k] ** 2))) * mm if ok_p.any() else math.nan
            stats[AXES[k]] = (rms_a, rms_p)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.axvspan(0, settle_s, color=GRID, alpha=0.5, lw=0)
            ax.plot(tt, off[:, k] * mm, color=C_PX4, lw=1.4, label=f"flown: Position mode (rms {rms_a:.1f} mm)")
            if len(tp):
                ax.plot(tp - t0, P[:, k] * mm, color=C_PRED, lw=1.6,
                        label=f"predicted: wall_hover (rms {rms_p:.1f} mm)")
            ax.set_title(f"{AXES[k]}: off the hold point (model, PX4 lag {tau:.1f} s)", fontsize=10,
                         color=INK, loc="left")
            ax.set_xlabel("s since HOVER", color=INK2, fontsize=9)
            ax.set_ylabel("mm", color=INK2, fontsize=9)
            ax.legend(fontsize=8, loc="best", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    for r_ in (0, 2):
        axs[r_, 0].legend(fontsize=8, frameon=False, loc="best")
        for k in range(3):
            axs[r_, k].set_xlabel("s since HOVER", color=INK2, fontsize=9)
    axs[1, 0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(title or f"wall_hover session {sid}" + (" (dry run: nothing sent to PX4)" if dry else ""),
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
    return out, stats


# ------------------------------------------------------------ demo: a simulated dry-run flight


def demo(directory, t_end=60.0, seed=1, vio=1.0, wobble=1.0, params=None):
    """A dry-run flight, simulated: PX4 in Position mode holds its (drifting, VIO) estimate where the pilot
    puts it, through gusts; the pilot nudges it about; the camera (25 Hz, 60 ms late, noise, the true
    attitude) measures the tag and the wall; HOVER at 3 s. The real controller and log_record, as run()."""
    rng = np.random.default_rng(seed)
    params = params or HoverParams()
    D = params.distance_m
    yaw0 = math.radians(90.0)                      # facing east; the wall: east = 2.9
    wall_e = 2.9
    tag_w = np.array([0.0, wall_e, -1.4])
    cam_b = np.array([0.713, 0.0, 0.10])           # camera from the body centre, body FRD
    true = np.array([0.02, wall_e - (D + 0.07) - 0.713, -1.42])   # clicked 7 cm too far, 2 cm off
    v = np.zeros(3)
    drift, drift_v = np.zeros(3), np.zeros(3)
    hold0 = true.copy()
    wind = np.zeros(3)
    hist = deque(maxlen=200)
    ctl = HoverController(params, log=lambda s: None)
    fake = None
    lat = deque()
    ref = None
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "hover-demo.jsonl")

    def pilot(t):   # the hold point the pilot sets (NED offsets), smooth ramps
        def ramp(t, a, b):
            return min(max((t - a) / (b - a), 0.0), 1.0)
        # facing east: north is the camera's left, east is toward the wall
        return hold0 + np.array([0.06 * ramp(t, 14, 16) - 0.06 * ramp(t, 24, 26),       # 6 cm left, back
                                 0.05 * ramp(t, 30, 32) - 0.05 * ramp(t, 40, 42),       # 5 cm toward the wall, back
                                 -0.04 * ramp(t, 46, 47.5) + 0.04 * ramp(t, 52, 54)])   # 4 cm up, back down

    dt, t, k = 1 / 50, 0.0, 0
    with open(path, "w") as log:
        log.write(json.dumps(log_header(params, True, "demo (simulated)")) + "\n")
        while t < t_end:
            t += dt
            k += 1
            # wind: an OU gust process (m/s^2) on the velocity
            wind += -wind * dt / 2.0 + rng.normal(0, 0.06, 3) * math.sqrt(dt) * np.array([1, 1, 0.4])
            drift_v += -drift_v * dt / 5.0 + vio * rng.normal(0, 0.0005, 3) * math.sqrt(dt)   # VIO: slow wander
            drift += drift_v * dt
            est = true + drift
            v_cmd = 0.95 * (pilot(t) - est)
            v_cmd *= min(1.0, 0.5 / max(np.linalg.norm(v_cmd), 1e-9))
            acc = (v_cmd - v) / 0.4 + wind
            v += acc * dt
            true += v * dt
            yaw = yaw0 + wobble * math.radians(0.5) * math.sin(0.35 * t) + wobble * math.radians(0.2) * math.sin(1.3 * t + 1)
            r_nb_dir = rot_ned_body(0, 0, yaw)
            a_b = r_nb_dir.T @ acc
            att = (wobble * a_b[1] / 9.81, -wobble * a_b[0] / 9.81, yaw)   # tilt into the acceleration
            r_nc = rot_ned_body(*att) @ R_BODY_CAM_FORWARD
            est = true + drift
            hist.append((t, est.copy()))
            cam = true + rot_ned_body(*att) @ cam_b
            if k % 2 == 0:   # the camera: 25 Hz, 60 ms late
                p_tag = r_nc.T @ (tag_w - cam) + rng.normal(0, 0.0015, 3)
                n_c = r_nc.T @ np.array([0, -1.0, 0])
                d = (wall_e - cam[1]) + rng.normal(0, 0.0015)
                engage = 3.0 <= t < t_end - 2.0
                if engage and ref is None:
                    ref = p_tag.copy()   # held where it was in the image at the click
                m = dict(t=round(t, 3), engage=engage, session=1 if ref is not None else None, tag_id=19,
                         ref_cam=None if ref is None else ref.tolist(), tag_cam=p_tag.tolist(),
                         n_cam=n_c.tolist(), d=d, ahead=d)
                lat.append((t + 0.06, m))
            meas = None
            while lat and lat[0][0] <= t:
                meas = lat.popleft()[1]
            vs = dict(pos=est.copy(), att=att, mode=fake or "POSCTL", armed=True, in_air=True,
                      pos_at=lambda tq: min(hist, key=lambda s: abs(s[0] - tq))[1].copy())
            ctl.update(t, meas, vs)
            if ctl.want_mode is not None and ctl.want_mode != fake:
                fake = ctl.want_mode
            if ctl.state == "off":
                fake = None
            if meas is not None:
                st = ctl.status()
                st.update(px4="POSCTL DRY", armed=True)
                cmd_b = None
                if ctl.setpoint is not None:
                    cmd_b = rot_ned_body(*att).T @ (ctl.setpoint[0] - est)
                rec = log_record(t, st, meas, ctl, vs, cmd_b, True)
                log.write(json.dumps(rec) + "\n")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", help="a wall_hover --log file (hover-<time>.jsonl)")
    ap.add_argument("--session", type=int, default=None, help="which HOVER session (default: the longest)")
    ap.add_argument("--out", default=None, help="the PNG (default: next to the log)")
    ap.add_argument("--px4-tau", type=float, default=0.5,
                    help="the counterfactual's PX4 velocity lag (s): fit it on PX4 SITL first")
    ap.add_argument("--demo", metavar="DIR", default=None, help="simulate a dry-run flight into DIR and plot it")
    args = ap.parse_args()
    if args.demo:
        args.log = demo(args.demo)
        print(f"demo log: {args.log}")
    if not args.log:
        ap.error("a log file, or --demo DIR")
    header, recs = load(args.log)
    out = args.out or os.path.splitext(args.log)[0] + ".png"
    title = "wall_hover dry run -- SIMULATED demo flight (not real data)" if args.demo else None
    out, stats = plot(header, recs, args.session, out, args.px4_tau, title)
    print(f"plot: {out}")
    for ax, (a, p) in stats.items():
        print(f"  {ax:20s} off the hold point, rms: flown {a:5.1f} mm, predicted with wall_hover {p:5.1f} mm")


if __name__ == "__main__":
    main()
