"""Runs real.rod_servo and brings the arm home whatever happens to it.

rod_servo goes home by itself on everything it notices: the ground station link
or the leader arm frames lost, the flight controller's STOP, Esc / SIGTERM /
SIGINT / SIGHUP, an error in its loop (the camera gone, a bug), a plan that
hangs (--plan-timeout-s). What it can't handle is itself: a crash (segfault,
killed, out of memory) or a hang. So the guard runs it as a child and listens
for its heartbeat (UDP on localhost: every loop tick, with the rod's state and
the wall normal). When the child exits without saying it got home, or goes
quiet for --hang-s (longer where it says a step takes longer: startup, the way
home), the guard kills its process group, opens the motor bus itself and does
what rod_servo does on Esc: back out along the normal if the rod is at the
wall, step home (real.home_pose: straight in joint space, not wall-aware),
release the torque. Without a rod home pose it holds where it is, torque on.

The guard takes over only once the child has started the arm (its first
heartbeat); a child that fails before that (a calibration check, a missing
device) never moved it. Nothing helps when the motor bus itself is gone (USB
unplugged, the arm's power off): the servos hold their last command.

SIGINT / SIGTERM / SIGHUP to the guard reach the child as SIGTERM (back out, go
home, quit), and the guard waits for it. The child runs in its own session, so
a closed terminal or a Ctrl-C reaches it only this way.

    conda activate lerobot
    python -m real.arm_guard                                 # = python -m real.rod_servo, guarded
    python -m real.arm_guard -- --remote udp:5005 --display none
    python -m real.arm_guard --self-test                     # offline: fake children
"""

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time

class Heartbeat:
    """rod_servo's side: a JSON datagram to the guard per send(). With port None
    (not guarded) it does nothing; it never blocks or raises."""

    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if port else None
        self.addr = ("127.0.0.1", port)

    def send(self, state, deadline_s=None, **info):
        """state: the sequencer's, or startup / shutdown / done (home, quitting).
        deadline_s: the next heartbeat may take this long (default: the guard's --hang-s)."""
        if self.sock is None:
            return
        try:
            self.sock.sendto(json.dumps(dict(state=state, deadline_s=deadline_s, **info)).encode(), self.addr)
        except (OSError, TypeError, ValueError):
            pass


def guard(cmd, take_over, hang_s=10.0, startup_s=120.0, log=print):
    """Run cmd (+ --guard-port) until it exits; take_over(last heartbeat, cfg) if it
    failed after starting the arm. Returns the child's exit code, 1 after a take-over."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.1)
    child = subprocess.Popen(cmd + ["--guard-port", str(sock.getsockname()[1])], start_new_session=True)

    def forward(sig, _):
        log(f"guard: {signal.Signals(sig).name} -- asking rod_servo to back out and go home")
        try:
            os.kill(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    saved = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    last, cfg = None, None
    t_last, allowed = time.monotonic(), startup_s
    try:
        while True:
            try:
                beat = json.loads(sock.recv(65536))
                last, t_last = beat, time.monotonic()
                cfg = beat.get("cfg", cfg)
                allowed = beat.get("deadline_s") or hang_s
            except (socket.timeout, ValueError):
                pass
            code = child.poll()
            if code is not None:
                if last is not None and last["state"] == "done":
                    return code
                why = f"rod_servo {_exit_text(code)}" + (" before starting the arm" if last is None
                                                         else " without getting the arm home")
                break
            if time.monotonic() - t_last > allowed:
                why = f"rod_servo hung: no heartbeat for {allowed:.0f} s" + (
                    f" (last state: {last['state']})" if last is not None else " since it started")
                break
        _kill_group(child)
        if last is None:
            log(f"guard: {why} -- nothing to do")
            return code if code is not None else 1
        log(f"guard: {why} -- taking over the arm")
        take_over(last, cfg)
        return 1
    finally:
        _kill_group(child)
        for s, h in saved.items():
            signal.signal(s, h)
        sock.close()


def _exit_text(code):
    if code < 0:
        try:
            return f"was killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"was killed by signal {-code}"
    return f"exited with code {code}"


def _kill_group(child):
    """SIGKILL the child's process group (its planner and ffmpeg too) and reap it:
    the motor bus's serial port is free after this."""
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        child.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def take_over_arm(last, cfg, log=print):
    """The arm, after rod_servo died: back out along the normal if the rod was at the
    wall, step home, release the torque. Holds (torque on) where it can't get home."""
    import numpy as np

    from real.home_pose import load_home, move_to_home
    from real.rod_common import CALIB_PATH, PORT, Calibration, make_robot
    from real.rod_follower import action, read_q
    from so101.wall_collision import ArmCollisionModel, Wall, densify, plan_line

    cfg = dict(dict(calib=CALIB_PATH, port=PORT, max_step_deg=1.0, approach_step_deg=0.5, max_lag_deg=10.0,
                    standoff_m=0.05, contact_offset_m=0.005, clearance_m=0.03, tip_clearance_m=0.001),
               **(cfg or {}))
    chain, off, _, _ = Calibration(cfg["calib"]).chain()
    names = chain.names
    home = load_home()
    if home is not None and home.get("arm") != "rod":
        home = None
    robot = make_robot(cfg["port"], cfg["max_step_deg"] + cfg["max_lag_deg"], release_on_exit=False)
    for attempt in range(10):
        try:
            robot.bus.connect()
            break
        except Exception as e:   # noqa: BLE001 -- the port may take a moment to come free
            log(f"guard: motor bus: {e!r}" + (" -- retrying" if attempt < 9 else ""))
            time.sleep(1.0)
    else:
        log("guard: no motor bus -- the servos hold their last command")
        return False
    homed = False
    try:
        if not robot.bus.is_calibrated:
            log("guard: motor calibration differs from the calibration file -- not moving the arm")
            return False
        # Hold where it is (torque on, even if rod_servo released it), then move from there.
        robot.bus.sync_write("Goal_Position", robot.bus.sync_read("Present_Position"))
        robot.bus.enable_torque()
        q = read_q(robot, names) + off
        if last["state"] in ("contact", "backout") and last.get("n") is not None:
            n = np.array(last["n"])
            model = (ArmCollisionModel(chain, Wall(*map(np.array, last["wall"])), clearance=cfg["clearance_m"],
                                       tip_clearance=cfg["tip_clearance_m"]) if last.get("wall") else None)
            tip = chain.fk(q)[:3, 3]
            out = max(0.01, cfg["standoff_m"] - cfg["contact_offset_m"])
            line = plan_line(chain, model, q, tip + out * n, -n, min_length=0.005)
            if line is None:
                log("guard: can't back out along the normal -- going home from here")
            else:
                log(f"guard: backing out {line['length_m'] * 100:.1f} cm along the normal")
                for wp in densify(line["waypoints"], math.radians(cfg["approach_step_deg"])):
                    robot.send_action(action(names, wp - off))
                    time.sleep(1.0 / 30)
        if home is None:
            log("guard: no rod home pose (python -m real.save_home_pose) -- holding here, torque on")
            return False
        move_to_home(robot, home=home, step_deg=cfg["max_step_deg"])
        homed = True
        log("guard: the arm is home -- releasing the torque")
        return True
    finally:
        robot.bus.disconnect(disable_torque=homed)


# ------------------------------------------------------------ self-test

FAKE_CHILD = r"""
import json, os, signal, socket, sys, time
port = int(sys.argv[sys.argv.index("--guard-port") + 1])
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
send = lambda state, **kw: s.sendto(json.dumps(dict(state=state, **kw)).encode(), ("127.0.0.1", port))
script = sys.argv[1]
if script == "early-exit":
    sys.exit(2)
if script == "startup-hang":
    time.sleep(100)
signal.signal(signal.SIGTERM, lambda *_: (send("shutdown"), time.sleep(0.1), send("done"), sys.exit(0)))
send("startup", deadline_s=1.0, cfg=dict(port="fake"))
for i in range(10):
    send("contact", n=[0, 0, 1], wall=[[0, 0, 1], [0, 0, -0.1]])
    time.sleep(0.02)
if script == "clean":
    send("done"); sys.exit(0)
if script == "crash":
    os.kill(os.getpid(), signal.SIGSEGV)
if script == "error-exit":
    sys.exit(1)
if script == "long-step":
    send("shutdown", deadline_s=1.0); time.sleep(0.6); send("done"); sys.exit(0)
if script in ("hang", "wait-for-term"):
    if script == "wait-for-term":
        for _ in range(500):
            send("idle"); time.sleep(0.02)
    time.sleep(100)
"""


def _self_test():
    cases = [  # (script, signal the guard after s, expect a take-over, expected exit code)
        ("clean", None, False, 0),
        ("early-exit", None, False, 2),
        ("startup-hang", None, False, 1),
        ("crash", None, True, 1),
        ("error-exit", None, True, 1),
        ("hang", None, True, 1),
        ("long-step", None, False, 0),
        ("wait-for-term", 0.3, False, 0),
    ]
    ok = True
    for script, sig_after, want_take, want_code in cases:
        taken = []
        if sig_after is not None:
            threading.Timer(sig_after, os.kill, (os.getpid(), signal.SIGTERM)).start()
        t = time.monotonic()
        code = guard([sys.executable, "-c", FAKE_CHILD, script], lambda last, cfg: taken.append((last, cfg)),
                     hang_s=0.3, startup_s=0.5, log=lambda s: None)
        dt = time.monotonic() - t
        good = bool(taken) == want_take and code == want_code and dt < 3.0
        if want_take and taken:
            last, cfg = taken[0]
            good = good and cfg == dict(port="fake") and last["state"] == "contact" and last["n"] == [0, 0, 1]
        print(f"  {script:14s} exit {code:3d}, take-over {'yes' if taken else 'no ':3s} "
              f"({taken[0][0]['state'] if taken else '-'}), {dt:.1f} s  {'ok' if good else 'FAILED'}")
        ok = ok and good
    print("arm guard self-test:", "ok" if ok else "FAILED")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hang-s", type=float, default=10.0,
                   help="take over when rod_servo's loop sends no heartbeat for this long (its inline plans "
                        "-- home, back-outs -- take up to a few s on the Jetson)")
    p.add_argument("--startup-s", type=float, default=120.0,
                   help="kill rod_servo if it hasn't started the arm (first heartbeat) after this long")
    p.add_argument("--self-test", action="store_true", help="offline test with fake children, no hardware")
    p.add_argument("servo_args", nargs=argparse.REMAINDER, help="-- then real.rod_servo's arguments")
    args = p.parse_args()
    if args.self_test:
        return 0 if _self_test() else 1
    servo_args = args.servo_args[1:] if args.servo_args[:1] == ["--"] else args.servo_args
    return guard([sys.executable, "-m", "real.rod_servo", *servo_args], take_over_arm,
                 hang_s=args.hang_s, startup_s=args.startup_s)


if __name__ == "__main__":
    sys.exit(main())
