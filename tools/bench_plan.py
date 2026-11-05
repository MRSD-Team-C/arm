"""Benchmark rod_servo's contact planning (real.rod_common.plan_contact), to see
whether a code change makes it faster -- on the desktop now, on the Jetson later.

run: replays contact plans in rod_servo's plan-log format (--plan-log), each with
its start pose, target, wall, parameters and the calibration in the log's header:
by default bench/scenarios.jsonl, a fixed set (SCENARIOS) that plans quickly,
slowly, and fails (aim, reach), from home and from a contact (a follow); with
--from, the plans logged on the real arm (--slowest N: the N that took longest
live). The inputs are frozen, so a recalibration doesn't change the work. The
planner is deterministic, so every run does exactly the same work. Each plan is
timed --repeats times (median kept), pinned to one CPU with single-threaded
OpenBLAS, as in the Jetson's image. One extra pass counts the work, which is the
same on any machine: FK and Jacobian evaluations, IK solves, wall checks. Each
plan's result (path kind or failure, contact pose) is saved too, so a speed-up
that changes what is planned shows. Writes bench/<label>.json.

scenarios: (re)writes bench/scenarios.jsonl from SCENARIOS: board poses of the
tag-board calibration captures, the wall on the board's plane. Only needed to
change the set -- the baseline's timings are for the committed one.

stats: a live run's numbers from its log (rod_servo --plan-log DIR, or the ground
station's real.ground_station --record log, which holds the same records): per
target its plans, time from the pick to the contact, re-aims, the settled gap and
how it ended (with the time in the ground station's video); then plan times, the
loop's own plans (follow, retarget, ...), gaps and the loop's perf (fps, CPU).
--csv writes the per-target table.

compare: a table of runs against the first (time per plan, work counts, result
changes) and, with matplotlib, a chart (bench/compare.png). Given a run on the
Jetson and one on the desktop of the same code, it prints the Jetson/desktop
time ratio; pass that as --jetson-factor to estimate Jetson times of desktop runs.

    conda activate lerobot
    python -m tools.bench_plan run --label baseline
    python -m tools.bench_plan run --label faster-ik --profile   # + where the time goes
    python -m tools.bench_plan compare bench/baseline.json bench/faster-ik.json
    python -m tools.bench_plan run --from logs/plans-20261104-*.jsonl --slowest 20 --label live-base
    python -m tools.bench_plan stats logs/ground-20261104-*.jsonl --csv logs/targets.csv

    # on the Jetson, in the servo image (the same code as a desktop run):
    docker compose run --rm -v $PWD/bench:/app/bench servo \\
        python -m tools.bench_plan run --label jetson-<commit>
"""

import os

# Before numpy is imported: one BLAS thread, as the servo image sets it.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime

import numpy as np

from real.rod_common import BOARD_PATH, CALIB_DIR, CALIB_PATH, COUNTED, Calibration, PlanError, count_work, plan_contact
from real.rod_servo import BoardFrame, Params
from so101.wall_collision import ArmCollisionModel, Wall

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "bench")
SCENARIO_FILE = os.path.join(OUT_DIR, "scenarios.jsonl")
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


def scenario_name(cap, ij, start):
    t = FAR if ij == FAR else "({},{})".format(*ij)
    s = "home" if start is None else "({},{})".format(*start)
    return f"b{cap} {s}->{t}"


def make_scenarios(args):
    """Write SCENARIOS as a plan log (header + a contact record each, with a name)."""
    calib_data = json.load(open(args.calib))
    calib = Calibration(data=calib_data)
    chain, off, _, _ = calib.chain()
    q_home = np.clip(np.radians(HOME_DEG) + off, chain.lower, chain.upper)
    caps = json.load(open(args.points))["points"]
    circles = {(c["i"], c["j"]): np.array(c["xyz_m"]) for c in json.load(open(BOARD_PATH))["circles"]}
    circles[FAR] = np.array([0.9, 0.0, 0.0])
    p = Params()

    def target(cap, ij):
        frame = BoardFrame(calib.R @ np.array(caps[cap]["R_cam_board"]),
                           calib.to_base(np.array(caps[cap]["t_cam_board"])), calib.k)
        wall = Wall(frame.normal, frame.t)
        return frame.point(circles[ij]), frame.normal, wall

    recs = [dict(kind="start", calib_file=args.calib, calib=calib_data, params=asdict(p), points_file=args.points)]
    for cap, ij, start in SCENARIOS:
        q0 = q_home
        if start is not None:
            point, n, wall = target(cap, start)
            model = ArmCollisionModel(chain, wall, clearance=p.clearance_m, tip_clearance=p.tip_clearance_m)
            q0 = plan_contact(chain, model, q_home, point, n, p.contact_offset_m, p.standoff_m,
                              p.max_angle_deg)["q_contact"]
        point, n, wall = target(cap, ij)
        recs.append(dict(kind="contact", name=scenario_name(cap, ij, start), q_start=q0.tolist(),
                         point=point.tolist(), normal=n.tolist(), wall_n=wall.n.tolist(), wall_p0=wall.p0.tolist()))
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    print(f"saved {len(recs) - 1} scenarios to {args.out}")


def load_plans(paths, slowest=None):
    """[(name, q_start, plan args, live plan_s or None)] of the contact plans in plan logs,
    each on the chain of its log's calibration."""
    recs = []
    for path in paths:
        header, chain = None, None
        for line_no, line in enumerate(open(path), 1):
            rec = json.loads(line)
            if rec["kind"] == "start":
                header, chain = rec, Calibration(data=rec["calib"]).chain()[0]
            elif rec["kind"] == "contact" and "q_start" in rec:
                stem = os.path.basename(path).split("-", 1)[-1].removesuffix(".jsonl")   # plans- / ground-
                name = rec.get("name") or f"{stem}:{line_no} {rec['target']}"[:40]
                recs.append((name, chain, header["params"], rec))
    if slowest:
        recs = sorted(recs, key=lambda r: -r[3].get("plan_s", 0.0))[:slowest]
    out = []
    for name, chain, p, rec in recs:
        model = ArmCollisionModel(chain, Wall(rec["wall_n"], rec["wall_p0"]), clearance=p["clearance_m"],
                                  tip_clearance=p["tip_clearance_m"])
        args = (chain, model, np.array(rec["point"]), np.array(rec["normal"]), p["contact_offset_m"],
                p["standoff_m"], p["max_angle_deg"])
        out.append((name, np.array(rec["q_start"]), args, rec.get("plan_s")))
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


def plan_work(q0, args):
    """Calls of each COUNTED function during one plan."""
    with count_work() as counts:
        plan_once(q0, args)
    return dict(counts)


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
    sources = args.from_logs or [SCENARIO_FILE]
    scen = load_plans(sources, args.slowest)
    if not scen:
        raise SystemExit("no contact plans in " + " ".join(sources))
    if args.only:
        scen = [s for s in scen if any(o in s[0] for o in args.only)]
    plan_once(*scen[0][1:3])   # warm-up: imports, caches

    results = []
    width = max(22, max(len(s[0]) for s in scen))
    for name, q0, pargs, live_s in scen:
        times = []
        for _ in range(args.repeats):
            res, dt = plan_once(q0, pargs)
            times.append(dt)
        counts = plan_work(q0, pargs)
        results.append(dict(name=name, times_s=times, median_s=float(np.median(times)), result=res,
                            counts=counts, live_s=live_s))
        what = res["kind"] if res["ok"] else "FAIL " + res["why"]
        live = "" if live_s is None else f"  (live {live_s * 1e3:5.0f})"
        print(f"{name:{width}s} {np.median(times) * 1e3:7.0f} ms  (min {min(times) * 1e3:5.0f}){live}  "
              f"fk {counts['fk']:6d}  {what}", flush=True)
    total = sum(r["median_s"] for r in results)
    print(f"{'total':{width}s} {total * 1e3:7.0f} ms")

    label = args.label or f"{_git()}-{platform.node()}"
    info = dict(label=label, git=_git(), host=platform.node(), arch=platform.machine(), cpu=_cpu_model(),
                pinned_cpu=args.cpu, python=platform.python_version(), numpy=np.__version__,
                openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"), repeats=args.repeats,
                time=datetime.now().isoformat(timespec="seconds"), total_s=total,
                source=[os.path.relpath(p, ROOT) for p in sources])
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
        for _, q0, pargs, _ in scen:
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
    w = max(22, max(len(n) for n in names))

    for r in runs:
        i = r["info"]
        print(f"{i['label']}: {i['git']} on {i['host']} ({i['arch']}, {i['cpu']}), {i['time']}")
    print()
    head = f"{'scenario':{w}s}" + "".join(f"{l[:16]:>18s}" for l in labels)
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
        print(f"{name:{w}s}" + "".join(cells))
    totals = [sum(s[n]["median_s"] for n in names if n in s) for s in by_name]
    print(f"{'total':{w}s}" + "".join(f"{t * 1e3:9.0f}" + (f" {t / totals[0]:5.2f}x" if k else "").ljust(9)
                                     for k, t in enumerate(totals)))

    print("\nwork per plan, summed over the scenarios (the same on every machine)")
    for key in COUNTED:
        sums = [sum(s[n]["counts"][key] for n in names if n in s) for s in by_name]
        print(f"{key:{w}s}" + "".join(f"{v:9d}" + (f" {v / max(sums[0], 1):5.2f}x" if k else "").ljust(9)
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


def _robot_records(path):
    """(robot records in their order, video t0 or None) of a plan log or a ground station
    log; robot records keep t (the robot's clock) and, from the ground station, t_rx
    (arrival, the ground's clock -- the video's)."""
    recs, t0, seen_start = [], None, False
    for line in open(path):
        rec = json.loads(line)
        if rec.get("src") == "ground":
            if rec["kind"] == "video":
                t0 = rec["t0"]
            continue
        if rec["kind"] == "start":   # sent again to a reconnected ground station
            if seen_start:
                continue
            seen_start = True
        recs.append(rec)
    recs.sort(key=lambda r: r["t"])
    return recs, t0


def _spread(xs, scale=1.0, unit="s", digits=2):
    xs = [x * scale for x in xs if x is not None]
    if not xs:
        return "-"
    return (f"median {np.median(xs):.{digits}f} {unit}, mean {np.mean(xs):.{digits}f}, "
            f"max {max(xs):.{digits}f}  (n {len(xs)})")


INLINE = ("retarget", "follow", "approach", "backout", "home", "escape")


def run_targets(recs, t0=None):
    """Per target n: label, source, t_pick, plans, reached, retargets, gap, outcome."""
    targets, cur = {}, None

    def get(n, rec):
        if n not in targets:   # a log from before the target records: from its first plan
            targets[n] = dict(n=n, label=rec.get("target") or rec.get("label"), source=None,
                              t_pick=rec["t"] - rec.get("latency_s", 0.0), t_rx=None, plans=[],
                              t_reached=None, retargets=0, retargets_ok=0, gap_m=None, end=None)
        return targets[n]

    settle_s = 0.7   # rod_servo.SETTLED_AFTER_S: settled records come this long after the contact
    for r in recs:
        k, n = r["kind"], r.get("n")
        if k == "target":
            cur = n
            tg = get(n, r)
            tg.update(label=r["label"], source=r["source"], t_pick=r["t"], t_rx=r.get("t_rx"))
        elif k == "contact" and n is not None:
            cur = n
            get(n, r)["plans"].append(r)
        elif k == "state" and n is not None:
            cur = n
            tg = get(n, r)
            if r["state"] == "contact" and r["reached"] and tg["t_reached"] is None:
                tg["t_reached"] = r["t"]
        elif k == "settled" and n is not None:
            tg = get(n, r)
            if tg["gap_m"] is None:
                tg["gap_m"] = r["gap_m"]
            if tg["t_reached"] is None:
                tg["t_reached"] = r["t"] - settle_s
        elif k == "retarget" and cur in targets:
            targets[cur]["retargets"] += 1
            targets[cur]["retargets_ok"] += bool(r.get("ok"))
        elif k == "release" and n in targets and targets[n]["end"] is None:
            targets[n]["end"] = r["why"]
    for tg in targets.values():
        tg["video_s"] = (tg["t_rx"] - t0) if t0 is not None and tg["t_rx"] is not None else None
        tg["reach_s"] = tg["t_reached"] - tg["t_pick"] if tg["t_reached"] is not None else None
        ok = [p for p in tg["plans"] if p["ok"]]
        tg["outcome"] = ("contact" if tg["t_reached"] is not None else
                         f"no contact ({tg['end']})" if tg["end"] else "no contact")
        tg["first_plan_s"] = tg["plans"][0].get("latency_s") if tg["plans"] else None
        tg["plans_ok"], tg["plans_n"] = len(ok), len(tg["plans"])
    return [targets[n] for n in sorted(targets)]


def stats(args):
    rows = []
    for path in args.logs:
        recs, t0 = _robot_records(path)
        if not recs:
            print(f"{path}: no robot records")
            continue
        head = next((r for r in recs if r["kind"] == "start"), None)
        span = recs[-1]["t"] - recs[0]["t"]
        print(f"\n=== {path}  ({span / 60:.1f} min" + (", with video" if t0 is not None else "") + ")")
        if head is not None:
            p = head["params"]
            print(f"params: contact offset {p['contact_offset_m'] * 1e3:.0f} mm, standoff {p['standoff_m'] * 1e2:.0f} cm, "
                  f"max angle {p['max_angle_deg']:g} deg, replan {p['replan_m'] * 1e2:g} cm / {p['replan_deg']:g} deg; "
                  f"calibration rms {head.get('calib', {}).get('position_rms_mm', float('nan')):.1f} mm")
        targets = run_targets(recs, t0)
        print(f"\n{'#':>3} {'target':<22} {'src':<6} {'video':>7} {'plans':>5} {'1st plan':>8} {'reach':>7} "
              f"{'re-aims':>7} {'gap mm':>6}  outcome")
        def fmt(x, f):
            return "-" if x is None else f(x)

        for tg in targets:
            video = fmt(tg["video_s"], lambda v: f"{int(v // 60)}:{v % 60:04.1f}")
            first = fmt(tg["first_plan_s"], lambda x: f"{x:.2f} s")
            reach = fmt(tg["reach_s"], lambda x: f"{x:.1f} s")
            gap = fmt(tg["gap_m"], lambda x: f"{x * 1e3:.1f}")
            plans, aims = f"{tg['plans_ok']}/{tg['plans_n']}", f"{tg['retargets_ok']}/{tg['retargets']}"
            print(f"{tg['n']:>3} {str(tg['label'])[:22]:<22} {tg['source'] or '-':<6} {video:>7} {plans:>5} "
                  f"{first:>8} {reach:>7} {aims:>7} {gap:>6}  {tg['outcome']}")
            rows.append(dict(log=os.path.basename(path), **{k: tg[k] for k in (
                "n", "label", "source", "video_s", "plans_ok", "plans_n", "first_plan_s", "reach_s",
                "retargets", "retargets_ok", "gap_m", "outcome")}))
        reached = [tg for tg in targets if tg["reach_s"] is not None]
        print(f"\ntargets {len(targets)}, contact {len(reached)}"
              + (f" ({100 * len(reached) / len(targets):.0f} %)" if targets else ""))
        print(f"pick -> contact: {_spread([tg['reach_s'] for tg in reached])}")
        contact = [r for r in recs if r["kind"] == "contact"]
        print(f"contact plans: {sum(r['ok'] for r in contact)}/{len(contact)} ok; "
              f"request -> result {_spread([r.get('latency_s') for r in contact])}")
        if contact:
            busy = [r["cpu_s"] / r["plan_s"] for r in contact if r.get("plan_s")]
            print(f"  plan itself {_spread([r.get('plan_s') for r in contact])}; CPU/wall "
                  f"{np.mean(busy):.2f} (below 1: the planner waited for the CPU)")
            fails = {}   # by reason, the numbers in it as N
            for r in contact:
                if not r["ok"]:
                    why = re.sub(r"[-+]?\d+(\.\d+)?", "N", r["result"])
                    fails[why] = fails.get(why, 0) + 1
            for why, c in sorted(fails.items(), key=lambda x: -x[1]):
                print(f"  failed x{c}: {why}")
        print("in the loop:")
        for kind in INLINE:
            rs = [r for r in recs if r["kind"] == kind]
            if rs:
                print(f"  {kind:<9} {sum(bool(r['ok']) for r in rs)}/{len(rs)} ok, "
                      f"{_spread([r.get('plan_s') for r in rs], 1e3, 'ms', 1)}")
        gaps = [r["gap_m"] for r in recs if r["kind"] == "settled"]
        if gaps:
            plan_m = next(r["planned_m"] for r in recs if r["kind"] == "settled")
            print(f"settled gap (planned {plan_m * 1e3:.0f} mm): mean {np.mean(gaps) * 1e3:.1f} mm, "
                  f"std {np.std(gaps) * 1e3:.1f}, min {min(gaps) * 1e3:.1f}, max {max(gaps) * 1e3:.1f}  (n {len(gaps)})")
        perf = [r for r in recs if r["kind"] == "perf"]
        if perf:
            stages = {}
            for r in perf:
                for k, v in r["ms"].items():
                    stages.setdefault(k, []).append(v)
            print(f"loop: {_spread([r['fps'] for r in perf], 1, 'fps', 1)}, min {min(r['fps'] for r in perf):.1f}; "
                  f"CPU {np.mean([r['cpu_pct'] for r in perf]):.0f} % of a core (max "
                  f"{max(r['cpu_pct'] for r in perf):.0f}), load {np.mean([r['load1'] for r in perf]):.1f}")
            print("  ms/frame: " + "  ".join(f"{k} {np.mean(v):.1f}" for k, v in stages.items()))
            ranged = [r for r in perf if r.get("q_min") is not None]
            if ranged:
                lo, hi = np.min([r["q_min"] for r in ranged], 0), np.max([r["q_max"] for r in ranged], 0)
                print("joint readings (deg): " + "  ".join(
                    f"{n} {a:+.1f}..{b:+.1f}" for n, a, b in zip(ranged[0]["joints"], lo, hi)))
    if args.csv and rows:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nsaved {args.csv} ({len(rows)} targets)")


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
    r.add_argument("--from", dest="from_logs", nargs="+", metavar="JSONL",
                   help="replay the contact plans of these rod_servo plan logs instead of bench/scenarios.jsonl")
    r.add_argument("--slowest", type=int, help="with --from: only the N plans that took longest live")
    m = sub.add_parser("scenarios", help="write SCENARIOS to bench/scenarios.jsonl")
    m.add_argument("--calib", default=CALIB_PATH)
    m.add_argument("--points", default=os.path.join(CALIB_DIR, "tag_calibration_points.json"),
                   help="tag-board calibration captures (the board poses)")
    m.add_argument("--out", default=SCENARIO_FILE)
    st = sub.add_parser("stats", help="a live run's numbers from its plan log or ground station log")
    st.add_argument("logs", nargs="+", metavar="JSONL")
    st.add_argument("--csv", help="also write the per-target table here")
    c = sub.add_parser("compare", help="compare runs against the first")
    c.add_argument("files", nargs="+")
    c.add_argument("--out", default=os.path.join(OUT_DIR, "compare.png"), help="chart (needs matplotlib)")
    c.add_argument("--jetson-factor", type=float, help="Jetson/desktop time ratio, to estimate Jetson times")
    args = p.parse_args(argv)
    if args.cmd == "run":
        args.cpu = None if args.cpu is not None and args.cpu < 0 else args.cpu
        run(args)
    elif args.cmd == "scenarios":
        make_scenarios(args)
    elif args.cmd == "stats":
        stats(args)
    else:
        compare(args)


if __name__ == "__main__":
    sys.exit(main())
