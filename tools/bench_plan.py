"""Benchmark rod_servo's contact planning (real.rod_common.plan_contact), to see
whether a code change makes it faster -- on the desktop now, on the Jetson later.

run: a fixed set of plans (SCENARIOS) on the calibrated rod chain: board poses
from calibration/tag_calibration_points.json, the wall on the board's plane, the
arm starting at home or at a contact (a follow/replan), targets that plan
quickly, slowly, and fail (aim, reach). The planner is deterministic, so every
run does exactly the same work. Each plan is timed --repeats times (median kept),
pinned to one CPU with single-threaded OpenBLAS, as in the Jetson's image. One
extra pass counts the work, which is the same on any machine: FK and Jacobian
evaluations, IK solves, wall checks. Each plan's result (path kind or failure,
contact pose) is saved too, so a speed-up that changes what is planned shows.
Writes bench/<label>.json.

compare: a table of runs against the first (time per plan, work counts, result
changes) and, with matplotlib, a chart (bench/compare.png). Given a run on the
Jetson and one on the desktop of the same code, it prints the Jetson/desktop
time ratio; pass that as --jetson-factor to estimate Jetson times of desktop runs.

    conda activate lerobot
    python -m tools.bench_plan run --label baseline
    python -m tools.bench_plan run --label faster-ik --profile   # + where the time goes
    python -m tools.bench_plan compare bench/baseline.json bench/faster-ik.json

    # on the Jetson, in the servo image (the same code as a desktop run):
    docker compose run --rm -v $PWD/bench:/app/bench arm-servo \\
        python -m tools.bench_plan run --label jetson-<commit>
"""

import os

# Before numpy is imported: one BLAS thread, as the servo image sets it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

import so101.ik as ik_mod
from real.rod_common import BOARD_PATH, CALIB_DIR, Calibration, PlanError, plan_contact
from real.rod_servo import BoardFrame, Params
from so101.ik import Chain
from so101.wall_collision import ArmCollisionModel, Wall

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "bench")
HOME_DEG = [-1.8, 1.8, 90.7, -93.8, -84.0, 4.2]   # rod_servo's self-test home (servo readings)
FAR = "far"                                       # a board point 0.9 m out: out of reach

# (board capture, target circle, start: None = home, or the circle whose contact
# the arm is at). Desktop times at baseline in the comments.
SCENARIOS = [
    (15, (1, 0), None),        # fast, ~0.16 s
    (1, (-1, 1), None),        # fast
    (40, (0, 1), None),        # fast
    (40, (2, 1), None),        # medium, ~0.3 s
    (1, (0, 1), None),         # medium, ~0.5 s
    (36, (-1, 1), None),       # ~1 s
    (29, (0, -1), None),       # slow, ~2 s
    (40, (3, -1), None),       # slow, ~2.4 s
    (1, (1, 0), None),         # slow, ~2.6 s
    (36, (-1, 0), None),       # slow, ~2.7 s
    (40, (1, 0), (0, 1)),      # follow: from one contact to the next circle
    (36, (0, 1), (1, 1)),      # follow
    (1, (2, -1), None),        # fails: rod can't get within --max-angle-deg of the normal
    (29, (3, -1), None),       # fails: aim
    (1, FAR, None),            # fails: out of reach
]

COUNTED = {   # (owner, attribute): what plan_contact's work is measured in
    "fk": (Chain, "fk"),
    "jacobian": (Chain, "jacobian"),
    "ik_solve": (ik_mod, "_ik_single"),
    "ik_approach_solve": (ik_mod, "_ik_approach_single"),
    "wall_check": (ArmCollisionModel, "violation"),
}


def scenario_name(cap, ij, start):
    t = FAR if ij == FAR else "({},{})".format(*ij)
    s = "home" if start is None else "({},{})".format(*start)
    return f"b{cap} {s}->{t}"


def setup():
    """The chain, home and per-scenario (name, start q, plan args), as rod_servo plans them."""
    calib = Calibration()
    chain, off, _, _ = calib.chain()
    q_home = np.clip(np.radians(HOME_DEG) + off, chain.lower, chain.upper)
    caps = json.load(open(os.path.join(CALIB_DIR, "tag_calibration_points.json")))["points"]
    circles = {(c["i"], c["j"]): np.array(c["xyz_m"]) for c in json.load(open(BOARD_PATH))["circles"]}
    circles[FAR] = np.array([0.9, 0.0, 0.0])
    p = Params()

    def job(cap, ij):
        frame = BoardFrame(calib.R @ np.array(caps[cap]["R_cam_board"]),
                           calib.to_base(np.array(caps[cap]["t_cam_board"])), calib.k)
        model = ArmCollisionModel(chain, Wall(frame.normal, frame.t), clearance=p.clearance_m,
                                  tip_clearance=p.tip_clearance_m)
        return (chain, model, frame.point(circles[ij]), frame.normal, p.contact_offset_m, p.standoff_m,
                p.max_angle_deg)

    out = []
    for cap, ij, start in SCENARIOS:
        args = job(cap, ij)
        q0 = q_home
        if start is not None:
            ch, model, point, n, *rest = job(cap, start)
            q0 = plan_contact(ch, model, q_home, point, n, *rest)["q_contact"]
        out.append((scenario_name(cap, ij, start), q0, args))
    return out


def plan_once(q0, args):
    """(result summary, seconds) of one plan."""
    chain, model, point, n, offset, standoff, max_angle = args
    t = time.perf_counter()
    try:
        plan = plan_contact(chain, model, q0, point, n, offset, standoff, max_angle)
    except PlanError as e:
        return dict(ok=False, why=str(e)), time.perf_counter() - t
    dt = time.perf_counter() - t
    return dict(ok=True, kind=plan["kind"], angle_deg=round(plan["angle_deg"], 2),
                q_contact_deg=np.round(np.degrees(plan["q_contact"]), 2).tolist(),
                waypoints=len(plan["transit"]) + len(plan["line"])), dt


def count_work(q0, args):
    """Calls of each COUNTED function during one plan."""
    counts = dict.fromkeys(COUNTED, 0)
    saved = {}
    for key, (owner, attr) in COUNTED.items():
        fn = saved[key] = getattr(owner, attr)

        def wrapped(*a, _fn=fn, _key=key, **kw):
            counts[_key] += 1
            return _fn(*a, **kw)
        setattr(owner, attr, wrapped)
    try:
        plan_once(q0, args)
    finally:
        for key, (owner, attr) in COUNTED.items():
            setattr(owner, attr, saved[key])
    return counts


def _git():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "so101", "real"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip() != ""
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def run(args):
    if args.cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {args.cpu})
    scen = setup()
    if args.only:
        scen = [s for s in scen if any(o in s[0] for o in args.only)]
    plan_once(*scen[0][1:])   # warm-up: imports, caches

    results = []
    for name, q0, pargs in scen:
        times = []
        for _ in range(args.repeats):
            res, dt = plan_once(q0, pargs)
            times.append(dt)
        counts = count_work(q0, pargs)
        results.append(dict(name=name, times_s=times, median_s=float(np.median(times)), result=res,
                            counts=counts))
        what = res["kind"] if res["ok"] else "FAIL " + res["why"]
        print(f"{name:22s} {np.median(times) * 1e3:7.0f} ms  (min {min(times) * 1e3:5.0f})  "
              f"fk {counts['fk']:6d}  {what}", flush=True)
    total = sum(r["median_s"] for r in results)
    print(f"{'total':22s} {total * 1e3:7.0f} ms")

    label = args.label or f"{_git()}-{platform.node()}"
    info = dict(label=label, git=_git(), host=platform.node(), arch=platform.machine(), cpu=_cpu_model(),
                pinned_cpu=args.cpu, python=platform.python_version(), numpy=np.__version__,
                openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"), repeats=args.repeats,
                time=datetime.now().isoformat(timespec="seconds"), total_s=total)
    os.makedirs(OUT_DIR, exist_ok=True)
    path = args.out or os.path.join(OUT_DIR, f"{label}.json")
    with open(path, "w") as f:
        json.dump(dict(info=info, scenarios=results), f, indent=1)
    print(f"saved {path}")

    if args.profile:
        import cProfile
        import pstats

        prof = cProfile.Profile()
        prof.enable()
        for _, q0, pargs in scen:
            plan_once(q0, pargs)
        prof.disable()
        stats = pstats.Stats(prof).strip_dirs()
        print("\n--- one pass, by own time (tottime):")
        stats.sort_stats("tottime").print_stats(15)
        print("--- by cumulative time:")
        stats.sort_stats("cumulative").print_stats(20)


def _same_result(a, b):
    """Plans agree: same success, kind / reason, contact pose within 0.1 deg."""
    if a["ok"] != b["ok"]:
        return False
    if not a["ok"]:
        return a["why"].split("(")[0] == b["why"].split("(")[0]
    return a["kind"] == b["kind"] and np.allclose(a["q_contact_deg"], b["q_contact_deg"], atol=0.1)


def compare(args):
    runs = [json.load(open(p)) for p in args.files]
    base = runs[0]
    names = [s["name"] for s in base["scenarios"]]
    by_name = [{s["name"]: s for s in r["scenarios"]} for r in runs]
    labels = [r["info"]["label"] for r in runs]

    for r in runs:
        i = r["info"]
        print(f"{i['label']}: {i['git']} on {i['host']} ({i['arch']}, {i['cpu']}), {i['time']}")
    print()
    head = f"{'scenario':22s}" + "".join(f"{l[:16]:>18s}" for l in labels)
    print("median time per plan (ms), vs the first run; * = different result from the first run")
    print(head)
    for name in names:
        cells = []
        for k, s in enumerate(by_name):
            if name not in s:
                cells.append(f"{'-':>18s}")
                continue
            ms = s[name]["median_s"] * 1e3
            mark = "" if _same_result(s[name]["result"], by_name[0][name]["result"]) else "*"
            rel = "" if k == 0 else f" {ms / (by_name[0][name]['median_s'] * 1e3):5.2f}x"
            cells.append(f"{ms:9.0f}{rel}{mark}".rjust(18))
        print(f"{name:22s}" + "".join(cells))
    totals = [sum(s[n]["median_s"] for n in names if n in s) for s in by_name]
    print(f"{'total':22s}" + "".join(f"{t * 1e3:9.0f}" + (f" {t / totals[0]:5.2f}x" if k else "").ljust(9)
                                     for k, t in enumerate(totals)))

    print("\nwork per plan, summed over the scenarios (the same on every machine)")
    for key in COUNTED:
        sums = [sum(s[n]["counts"][key] for n in names if n in s) for s in by_name]
        print(f"{key:22s}" + "".join(f"{v:9d}" + (f" {v / max(sums[0], 1):5.2f}x" if k else "").ljust(9)
                                     for k, v in enumerate(sums)))

    # Same work on an aarch64 run and an x86 one: their time ratio is the Jetson factor.
    for a in range(len(runs)):
        for b in range(len(runs)):
            if runs[a]["info"]["arch"] == "aarch64" and runs[b]["info"]["arch"] != "aarch64":
                common = [n for n in names if n in by_name[a] and n in by_name[b]
                          and by_name[a][n]["counts"] == by_name[b][n]["counts"]]
                if common:
                    ratios = [by_name[a][n]["median_s"] / by_name[b][n]["median_s"] for n in common]
                    print(f"\n{labels[a]} / {labels[b]}: same work on {len(common)} plans, time ratio "
                          f"median {np.median(ratios):.2f} (range {min(ratios):.2f}-{max(ratios):.2f}) "
                          f"-> --jetson-factor {np.median(ratios):.2f}")
    if args.jetson_factor:
        print(f"\nestimated Jetson total (x{args.jetson_factor:g}): " + ", ".join(
            f"{l} {t * args.jetson_factor:.1f} s" for l, t, r in zip(labels, totals, runs)
            if r["info"]["arch"] != "aarch64"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(no matplotlib: no chart)")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 0.38 * len(names) + 2), sharey=True)
    y = np.arange(len(names))
    h = 0.8 / len(runs)
    for k, (s, l) in enumerate(zip(by_name, labels)):
        off = (k - (len(runs) - 1) / 2) * h
        ms = [s[n]["median_s"] * 1e3 if n in s else np.nan for n in names]
        fk = [s[n]["counts"]["fk"] if n in s else np.nan for n in names]
        ax1.barh(y + off, ms, h, label=f"{l} (total {totals[k]:.1f} s)")
        ax2.barh(y + off, fk, h, label=l)
    ax1.set_yticks(y, names)
    ax1.invert_yaxis()
    ax1.set_xlabel("median plan time (ms)")
    ax2.set_xlabel("FK evaluations per plan (machine independent)")
    for ax in (ax1, ax2):
        ax.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8)
    fig.suptitle("rod_servo contact planning (tools/bench_plan.py)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"\nsaved {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="time the scenarios, save bench/<label>.json")
    r.add_argument("--label", help="name of this run (default: <commit>-<host>)")
    r.add_argument("--out", help="output JSON (default: bench/<label>.json)")
    r.add_argument("--repeats", type=int, default=3, help="timed plans per scenario (median kept)")
    r.add_argument("--cpu", type=int, default=1, help="pin to this CPU (-1: don't pin)")
    r.add_argument("--only", nargs="+", help="only scenarios whose name contains one of these")
    r.add_argument("--profile", action="store_true", help="also cProfile one pass")
    c = sub.add_parser("compare", help="compare runs against the first")
    c.add_argument("files", nargs="+")
    c.add_argument("--out", default=os.path.join(OUT_DIR, "compare.png"), help="chart (needs matplotlib)")
    c.add_argument("--jetson-factor", type=float, help="Jetson/desktop time ratio, to estimate Jetson times")
    args = p.parse_args(argv)
    if args.cmd == "run":
        args.cpu = None if args.cpu is not None and args.cpu < 0 else args.cpu
        run(args)
    else:
        compare(args)


if __name__ == "__main__":
    sys.exit(main())
