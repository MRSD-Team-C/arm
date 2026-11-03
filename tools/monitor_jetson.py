"""Record and plot what uses the Jetson's CPU, RAM and GPU while the arm (and VIO) run.

record (on the Jetson host, not in a container; standard library only): every
--interval s it reads /proc for the whole system and for every process, sums
the processes into groups, and appends a row to samples.csv. On exit (Ctrl-C or
--duration) it saves the arm container's log (rod_servo's perf lines and events)
next to it, from the start of the recording.

  rod_servo main     the servo loop (camera, tags, wall, arm), real.rod_servo
  rod_servo planner  its planning worker process
  ffmpeg (H.264)     the video encoder (rod_servo --h264-port)
  VIO container      every process in the other running container(s)
  desktop & remote   Xorg, GNOME, AnyDesk, rviz2 and the like on the host
  other              the rest: other host processes and kernel threads

plot (needs matplotlib -- the Jetson's python3 has it): samples.csv (+ the arm
log) -> monitor.png with four panels: system CPU / RAM / GPU (%), CPU cores per
group, resident RAM per group (MiB), rod_servo's loop rate (fps). Arm events
(START, STOP, TELEOP, AUTO, a target, LINK LOST) are dashed lines across them.

    python3 tools/monitor_jetson.py record                     # Ctrl-C to stop
    python3 tools/monitor_jetson.py record --duration 120 --interval 2
    python3 tools/monitor_jetson.py plot logs/monitor-20261102-201100
"""

import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

GROUPS = ("rod_servo main", "rod_servo planner", "ffmpeg (H.264)", "VIO container", "desktop & remote", "other")
ARM_CONTAINER = "arm-servo"
DESKTOP = re.compile(r"^(Xorg|gnome-shell|gnome-session.*|gsd-.*|mutter.*|anydesk|rviz2|nautilus|gnome-terminal.*|"
                     r"Xwayland|pulseaudio|pipewire.*|tracker-miner.*)$")
CONTAINER_ID = re.compile(r"docker[-/]([0-9a-f]{64})")
GPU_LOAD = ("/sys/devices/platform/bus@0/17000000.gpu/load", "/sys/devices/platform/17000000.gpu/load",
            "/sys/devices/gpu.0/load")
TICK = os.sysconf("SC_CLK_TCK")
PAGE_MIB = os.sysconf("SC_PAGE_SIZE") / 2 ** 20


# ------------------------------------------------------------------ record

def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:  # the process is gone, or not ours to read
        return None


def _containers():
    """{container id: name} of the running containers ({} without docker)."""
    try:
        out = subprocess.run(["docker", "ps", "--no-trunc", "--format", "{{.ID}} {{.Names}}"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return dict(line.split(None, 1) for line in out.splitlines() if " " in line)


def _processes(containers):
    """{(pid, start time): (group, cpu ticks, rss MiB)} of every process now."""
    procs = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        stat = _read(f"/proc/{pid}/stat")
        if stat is None:
            continue
        comm = stat[stat.index(b"(") + 1:stat.rindex(b")")].decode(errors="replace")
        fields = stat[stat.rindex(b")") + 2:].split()
        ticks = int(fields[11]) + int(fields[12])           # utime + stime
        rss = int(fields[21]) * PAGE_MIB
        cmd = (_read(f"/proc/{pid}/cmdline") or b"").replace(b"\0", b" ").decode(errors="replace")
        m = CONTAINER_ID.search((_read(f"/proc/{pid}/cgroup") or b"").decode(errors="replace"))
        name = containers.get(m.group(1)) if m else None
        if name == ARM_CONTAINER:
            group = ("ffmpeg (H.264)" if comm == "ffmpeg" else
                     "rod_servo planner" if "multiprocessing.spawn" in cmd else
                     "rod_servo main" if "real.rod_servo" in cmd and comm != "docker-init" else "other")
        elif name is not None:
            group = "VIO container"
        elif DESKTOP.match(comm) or "anydesk" in cmd:
            group = "desktop & remote"
        else:
            group = "other"
        procs[(pid, fields[19])] = (group, ticks, rss)     # starttime: a reused pid is another process
    return procs


def _system_cpu():
    """(busy, total) jiffies over all cores since boot."""
    v = [int(x) for x in _read("/proc/stat").split(b"\n", 1)[0].split()[1:]]
    idle = v[3] + v[4]                                      # idle + iowait
    return sum(v) - idle, sum(v)


def _ram_pct():
    info = {line.split(b":")[0]: int(line.split()[1]) for line in _read("/proc/meminfo").splitlines()}
    return 100.0 * (1 - info[b"MemAvailable"] / info[b"MemTotal"])


def _gpu_pct(path):
    raw = _read(path) if path else None
    return float(raw) / 10.0 if raw else ""                 # the load file is in 1/1000


def record(args):
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs",
                                   datetime.now().strftime("monitor-%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    gpu = next((p for p in GPU_LOAD if os.path.exists(p)), None)
    cores = os.cpu_count()
    cols = ["time", "cpu_pct", "ram_pct", "gpu_pct"] + [f"{g} {k}" for k in ("cores", "rss_mib") for g in GROUPS]
    t_start = time.time()
    print(f"recording to {out}/samples.csv every {args.interval:g} s ({cores} cores"
          f"{', GPU load' if gpu else ', no GPU load file'}) -- Ctrl-C to stop")
    prev, prev_sys, prev_t = _processes(_containers()), _system_cpu(), time.time()
    with open(os.path.join(out, "samples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        try:
            while args.duration is None or time.time() - t_start < args.duration:
                time.sleep(args.interval)
                now, procs, sys_now = time.time(), _processes(_containers()), _system_cpu()
                dt = now - prev_t
                cpu = dict.fromkeys(GROUPS, 0.0)
                rss = dict.fromkeys(GROUPS, 0.0)
                for key, (group, ticks, mib) in procs.items():
                    before = prev.get(key)
                    cpu[group] += (ticks - before[1]) / TICK / dt if before else 0.0   # new: counted next time
                    rss[group] += mib
                busy = 100.0 * (sys_now[0] - prev_sys[0]) / max(sys_now[1] - prev_sys[1], 1)
                w.writerow([f"{now:.2f}", f"{busy:.1f}", f"{_ram_pct():.1f}", _gpu_pct(gpu)]
                           + [f"{cpu[g]:.3f}" for g in GROUPS] + [f"{rss[g]:.1f}" for g in GROUPS])
                f.flush()
                print(f"{datetime.now():%H:%M:%S}  CPU {busy:5.1f}%  "
                      + "  ".join(f"{g.split(' (')[0]} {cpu[g]:.2f}" for g in GROUPS if cpu[g] >= 0.05), flush=True)
                prev, prev_sys, prev_t = procs, sys_now, now
        except KeyboardInterrupt:
            pass
    since = datetime.fromtimestamp(t_start, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        log = subprocess.run(["docker", "logs", "-t", "--since", since, ARM_CONTAINER],
                             capture_output=True, text=True, timeout=30)
        with open(os.path.join(out, "arm.log"), "w") as f:
            f.write(log.stdout + log.stderr)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"arm log not saved: {e}")
    print(f"\nsaved {out}\nplot:  python3 {sys.argv[0]} plot {out}")


# ------------------------------------------------------------------ plot

# Reference palette (dataviz skill), light mode: categorical slots in fixed order, one per group.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
SYSTEM = {"CPU": "#2a78d6", "RAM": "#eb6834", "GPU": "#1baf7a"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
EVENTS = ((re.compile(r"remote: START"), "START"), (re.compile(r"remote: STOP"), "STOP"),
          (re.compile(r"remote: TELEOP"), "TELEOP"), (re.compile(r"remote: AUTO"), "AUTO"),
          (re.compile(r"^target #(\d+)"), "target #{0}"), (re.compile(r"LINK LOST"), "LINK LOST"),
          (re.compile(r"SIGTERM"), "SIGTERM"))
PERF = re.compile(r"perf: ([\d.]+) fps")


def _log_time(stamp):
    """docker logs -t stamp (UTC, e.g. 2026-11-03T01:11:00.123456789Z) -> epoch seconds."""
    whole = datetime.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    return whole + float("0" + stamp[19:].rstrip("Z"))


def _read_log(path):
    events, fps = [], []
    if not os.path.exists(path):
        return events, fps
    for line in open(path, errors="replace"):
        stamp, _, text = line.rstrip("\n").partition(" ")
        if not stamp[:4].isdigit():
            continue
        t = _log_time(stamp)
        m = PERF.search(text)
        if m:
            fps.append((t, float(m.group(1))))
            continue
        for pattern, label in EVENTS:
            m = pattern.search(text)
            if m:
                events.append((t, label.format(*m.groups())))
                break
    return events, fps


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(os.path.join(args.dir, "samples.csv"))))
    if not rows:
        raise SystemExit("no samples yet")
    local = lambda t: datetime.fromtimestamp(t)  # noqa: E731  (the Jetson's local time)
    t = [local(float(r["time"])) for r in rows]
    events, fps = _read_log(os.path.join(args.dir, "arm.log"))
    events = [(local(te), label) for te, label in events if float(rows[0]["time"]) - 5 <= te <= float(rows[-1]["time"])]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.facecolor": SURFACE,
                         "figure.facecolor": SURFACE})
    panels = 4 if fps else 3
    fig, axes = plt.subplots(panels, 1, figsize=(13, 3.0 * panels + 1.2), sharex=True)
    title = args.title or f"Jetson load, {t[0]:%b %d %H:%M:%S} - {t[-1]:%H:%M:%S}"
    fig.suptitle(title, fontsize=15, fontweight="bold", color=INK, x=0.06, ha="left")

    def style(ax, ylabel):
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", color=GRID, linewidth=1, linestyle="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for te, _ in events:
            ax.axvline(te, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)

    def line(ax, x, y, color, label):
        ax.plot(x, y, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", label=label, zorder=3)

    labels = {}   # ax -> [(x, y, text)], placed once the axis limits are known

    def end_label(ax, x, y, text):
        labels.setdefault(ax, []).append((x[-1], y[-1], text))

    def place_labels():
        """Direct labels at the line ends, pushed apart so they don't overlap (>= 6% of the axis)."""
        for ax, items in labels.items():
            lo, hi = ax.get_ylim()
            gap, prev = 0.06 * (hi - lo), None
            for x, y, text in sorted(items, key=lambda item: item[1]):
                y = y if y == y else lo
                y = max(y, lo + gap / 2) if prev is None else max(y, prev + gap)
                ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                            color=INK2, annotation_clip=False)
                prev = y

    # 1. system
    ax = axes[0]
    for key, col in (("CPU", "cpu_pct"), ("RAM", "ram_pct"), ("GPU", "gpu_pct")):
        y = [float(r[col]) if r[col] != "" else float("nan") for r in rows]
        if any(v == v for v in y):
            line(ax, t, y, SYSTEM[key], f"{key} used")
            end_label(ax, t, y, key)
    ax.set_ylim(0, 100)
    style(ax, "System usage (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1), frameon=False, labelcolor=INK2)
    for te, label in events:
        ax.annotate(label, (te, 100), xytext=(3, -2), textcoords="offset points", va="top", fontsize=8.5,
                    color=INK2, rotation=90)

    # 2. CPU cores per group, 3. RSS per group (groups that never show up are left out; colors stay per group)
    shown = [i for i, g in enumerate(GROUPS) if max(float(r[f"{g} cores"]) for r in rows) >= 0.02]
    top = sorted(shown, key=lambda i: -sum(float(r[f"{GROUPS[i]} cores"]) for r in rows))[:3]
    for ax, kind, ylabel in ((axes[1], "cores", "CPU cores used\n(1 core = 100% in top)"),
                             (axes[2], "rss_mib", "Resident RAM (MiB)")):
        for i in shown:
            y = [float(r[f"{GROUPS[i]} {kind}"]) for r in rows]
            line(ax, t, y, SERIES[i], GROUPS[i])
            if kind == "cores" and i in top:
                end_label(ax, t, y, GROUPS[i])
        ax.set_ylim(bottom=0)
        style(ax, ylabel)
        ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1), frameon=False, labelcolor=INK2)

    # 4. rod_servo loop rate
    if fps:
        ax = axes[3]
        ft = [local(x) for x, _ in fps]
        fy = [v for _, v in fps]
        line(ax, ft, fy, SERIES[0], "rod_servo loop")
        ax.set_ylim(0, max(32, max(fy) + 2))
        style(ax, "rod_servo loop (fps)\n(camera: 30)")

    place_labels()
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    axes[-1].set_xlabel(f"Jetson local time, {t[0]:%B %d, %Y}, samples every "
                        f"{(float(rows[-1]['time']) - float(rows[0]['time'])) / max(len(rows) - 1, 1):.0f} s")

    def stats(g):
        v = [float(r[f"{g} cores"]) for r in rows]
        return f"{g} {sum(v) / len(v):.2f} (max {max(v):.2f})"
    note = "Mean CPU cores (max): " + ", ".join(stats(GROUPS[i]) for i in shown)
    if fps:
        note += f".  rod_servo loop: mean {sum(fy) / len(fy):.1f} fps, min {min(fy):.1f}."
    fig.text(0.06, 0.01, note, fontsize=9, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = args.out or os.path.join(args.dir, "monitor.png")
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="sample the Jetson (on its host, not in a container)")
    r.add_argument("--interval", type=float, default=5.0, help="seconds between samples")
    r.add_argument("--duration", type=float, default=None, help="stop after this many seconds (default: Ctrl-C)")
    r.add_argument("--out", default=None, help="output directory (default: ~/arm/logs/monitor-<date>-<time>)")
    q = sub.add_parser("plot", help="samples.csv + arm.log -> monitor.png")
    q.add_argument("dir", help="a directory written by record")
    q.add_argument("--out", default=None, help="image path (default: <dir>/monitor.png)")
    q.add_argument("--title", default=None)
    args = p.parse_args()
    record(args) if args.cmd == "record" else plot(args)


if __name__ == "__main__":
    main()
