"""Rehearse the ground -> robot command traffic over a Herelink (or any) link.

The ground side sends what the real ground station will send:
  select_id / select_at   pick a circle by ID / by a click (u, v in 0-1)
  release / home          drop the target / drop it and return home
  mode teleop | auto      switch between leader-arm teleoperation and target tracking
  leader                  SO-101 leader arm joint angles (deg; gripper 0-100), streamed at
                          --rate Hz while in teleop mode -- simulated, or read from a real
                          leader arm with --leader-port
Commands carry a seq and are resent until acked (like real.remote_link); the
leader stream is fire-and-forget, and the robot side reports what it got.

Two paths, tried side by side (--path picks one):
  udp      JSON straight to the robot computer's IP (what real.remote_link speaks);
           works only if the link routes ordinary IP traffic
  mavlink  the same messages as compact text in MAVLink STATUSTEXT, via the Herelink
           ground unit's MAVLink port (UDP 14552, USB tethering) to the air unit, which
           hands them to the robot computer on its Ethernet MAVLink port (UDP 14550).
           STATUSTEXT is only a stand-in to test the path; the real link would use
           COMMAND_LONG / a compact joint message.

The robot side prints each command as it lands, plus a once-a-second line for the
leader stream (rate, loss, latest angles), and warns when the stream stalls for
more than 300 ms (the arm would hold). Standard library only (unless
--leader-port): copy this one file to the robot computer if the repo isn't there.

    # robot side (Jetson, or a stand-in PC on the air unit's Ethernet, 192.168.144.20)
    python3 herelink_probe.py robot
    # ground side (laptop USB-tethered to the Herelink ground unit)
    python3 herelink_probe.py ground --robot-ip 192.168.144.20 --scenario
    python3 herelink_probe.py ground --robot-ip 192.168.144.20            # type commands yourself
    python -m tools.herelink_probe ground --robot-ip 192.168.144.20 --leader-port /dev/ttyACM1

Typed commands (ground side, then Enter):
  s 2          select circle #2          c 0.62 0.41   click at (u, v)
  r            release                   h             home
  t            teleop mode (starts the leader stream)
  a            auto mode (stops it)      q             quit with a summary (also Ctrl-C)

The udp path needs a route to the air side network on the ground computer:
    sudo ip route add 192.168.144.0/24 via 192.168.42.129
"""

import argparse
import json
import math
import select
import socket
import struct
import sys
import time

GROUND_UNIT = ("192.168.42.129", 14552)   # Herelink ground unit, USB tethering
AIR_UNIT = ("192.168.144.10", 14550)      # Herelink air unit, Ethernet
UDP_PORT = 5005
SYSID = {"ground": 250, "robot": 251}     # ours, apart from Herelink's own (42) and QGC's (255)
COMPID = 191
MSG_HEARTBEAT, MSG_STATUSTEXT = 0, 253
CRC_EXTRA = {MSG_HEARTBEAT: 50, MSG_STATUSTEXT: 83}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
SHORT = ("pan", "lift", "elbow", "wrist", "roll", "grip")
STALL_S = 0.3        # leader stream gap after which the arm would hold
ECHO_EVERY = 15      # the robot echoes every Nth leader frame, for the stream's round trip time
RESEND_S, GIVE_UP_S = 0.3, 3.0


def stamp():
    return time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"


def say(*parts):
    print(stamp(), " ", *parts, flush=True)


def describe(msg):
    op = msg["op"]
    if op == "select_id":
        return f"select circle #{msg['id']}"
    if op == "select_at":
        return f"click at ({msg['u']:.2f}, {msg['v']:.2f})"
    if op == "mode":
        return f"mode -> {msg['mode']}"
    return op


# --- minimal MAVLink 2 framing (HEARTBEAT and STATUSTEXT only)

def _x25(data):
    crc = 0xFFFF
    for b in data:
        t = b ^ (crc & 0xFF)
        t = (t ^ (t << 4)) & 0xFF
        crc = ((crc >> 8) ^ (t << 8) ^ (t << 3) ^ (t >> 4)) & 0xFFFF
    return crc


class Mavlink:
    def __init__(self, sysid):
        self.sysid, self.seq = sysid, 0

    def pack(self, msgid, payload):
        hdr = struct.pack("<BBBBBB", len(payload), 0, 0, self.seq, self.sysid, COMPID) + msgid.to_bytes(3, "little")
        self.seq = (self.seq + 1) & 0xFF
        return b"\xfd" + hdr + payload + struct.pack("<H", _x25(hdr + payload + bytes([CRC_EXTRA[msgid]])))

    def heartbeat(self):  # type 18 = MAV_TYPE_ONBOARD_CONTROLLER, autopilot 8 = INVALID
        return self.pack(MSG_HEARTBEAT, struct.pack("<IBBBBB", 0, 18, 8, 0, 4, 3))

    def statustext(self, text):  # severity 6 = INFO
        assert len(text) <= 50, text
        return self.pack(MSG_STATUSTEXT, struct.pack("<B50s", 6, text.encode()))


def parse_mavlink(data):
    """Yield (sysid, compid, msgid, payload) for every MAVLink 1/2 frame in a datagram."""
    i = 0
    while i < len(data):
        if data[i] == 0xFD and i + 10 <= len(data):
            n, incompat = data[i + 1], data[i + 2]
            yield data[i + 5], data[i + 6], int.from_bytes(data[i + 7:i + 10], "little"), data[i + 10:i + 10 + n]
            i += 12 + n + (13 if incompat & 1 else 0)
        elif data[i] == 0xFE and i + 6 <= len(data):
            n = data[i + 1]
            yield data[i + 3], data[i + 4], data[i + 5], data[i + 6:i + 6 + n]
            i += 8 + n
        else:
            i += 1


def statustexts(data, from_sysid):
    for sysid, _, msgid, payload in parse_mavlink(data):
        if sysid == from_sysid and msgid == MSG_STATUSTEXT:
            yield payload[1:51].split(b"\0")[0].decode(errors="replace")


# Compact text for STATUSTEXT's 50 chars; JSON (same dicts) on the udp path.
def to_text(msg):
    op = msg["op"]
    if op == "leader":
        return f"L{msg['n']} " + " ".join(f"{x:.1f}" for x in msg["q"])
    if op == "echo":
        return f"E{msg['n']}"
    if op == "stats":
        return f"S {msg['rx']} {msg['lost']}"
    if op == "ack":
        return f"A{msg['seq']} {msg['result']}"
    if op == "hb":
        return "H"
    arg = {"select_id": lambda: str(msg["id"]), "select_at": lambda: f"{msg['u']:.3f} {msg['v']:.3f}",
           "mode": lambda: msg["mode"]}.get(op, lambda: "")()
    return f"C{msg['seq']} {op} {arg}".strip()


def from_text(text):
    head, *rest = text.split()
    kind, num = head[0], head[1:]
    if kind == "L":
        return dict(op="leader", n=int(num), q=[float(x) for x in rest])
    if kind == "E":
        return dict(op="echo", n=int(num))
    if kind == "S":
        return dict(op="stats", rx=int(rest[0]), lost=int(rest[1]))
    if kind == "A":
        return dict(op="ack", seq=int(num), result=" ".join(rest))
    if kind == "H":
        return dict(op="hb")
    if kind == "C":
        msg = dict(op=rest[0], seq=int(num))
        if msg["op"] == "select_id":
            msg["id"] = int(rest[1])
        elif msg["op"] == "select_at":
            msg["u"], msg["v"] = float(rest[1]), float(rest[2])
        elif msg["op"] == "mode":
            msg["mode"] = rest[1]
        return msg
    raise ValueError(text)


# --- the two paths, same interface: send(msg), recv() -> [msg], keepalive()

def _socket():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setblocking(False)
    return s


def _recv_all(sock):
    while True:
        try:
            yield sock.recvfrom(65535)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            continue  # e.g. ICMP port unreachable from an earlier send


class UdpPath:
    name = "udp"

    def __init__(self, dest=None, bind_port=0):
        self.sock = _socket()
        self.sock.bind(("0.0.0.0", bind_port))
        self.dest = dest        # robot side: learned from the ground station's datagrams
        self.fixed = dest is not None
        self.error = None

    def send(self, msg):
        if self.dest is None:
            return
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.dest)
            self.error = None
        except OSError as e:
            self.error = str(e)

    def recv(self):
        for data, addr in _recv_all(self.sock):
            if not self.fixed:
                self.dest = addr
            try:
                yield json.loads(data)
            except ValueError:
                pass

    def keepalive(self):
        self.send(dict(op="hb"))


class MavlinkPath:
    name = "mavlink"

    def __init__(self, dest, side):
        self.sock = _socket()
        self.sock.bind(("0.0.0.0", 0))
        self.dest, self.mav = dest, Mavlink(SYSID[side])
        self.peer_sysid = SYSID["robot" if side == "ground" else "ground"]
        self.error = None
        self.heard = False      # anything at all from the Herelink unit we talk to

    def _tx(self, data):
        try:
            self.sock.sendto(data, self.dest)
            self.error = None
        except OSError as e:
            self.error = str(e)

    def send(self, msg):
        self._tx(self.mav.statustext(to_text(msg)))

    def recv(self):
        for data, _ in _recv_all(self.sock):
            self.heard = True
            for text in statustexts(data, self.peer_sysid):
                try:
                    yield from_text(text)
                except (ValueError, IndexError):
                    pass

    def keepalive(self):
        # A Herelink unit only forwards to a MAVLink endpoint it has heard from.
        self._tx(self.mav.heartbeat())
        self.send(dict(op="hb"))


def open_paths(which, side, robot_ip=None, udp_port=UDP_PORT):
    paths = []
    if which in ("both", "udp"):
        paths.append(UdpPath((robot_ip, udp_port)) if side == "ground" else UdpPath(bind_port=udp_port))
    if which in ("both", "mavlink"):
        paths.append(MavlinkPath(GROUND_UNIT if side == "ground" else AIR_UNIT, side))
    return paths


# --- robot side

def robot(args):
    paths = open_paths(args.path, "robot", udp_port=args.udp_port)
    print(f"robot: udp on port {args.udp_port}, mavlink via the air unit {AIR_UNIT[0]}:{AIR_UNIT[1]} "
          f"({', '.join(p.name for p in paths)}). Ctrl-C quits.", flush=True)
    mode, selected = "auto", None
    st = {p.name: dict(connected=False, taken=set(), last_n=None, rx=0, lost=0, win_rx=0, q=None,
                       t_frame=None, stalled=False, ignored=0) for p in paths}
    t_keep = t_report = 0.0
    air_heard = False
    while True:
        select.select([p.sock for p in paths], [], [], 0.05)
        now = time.time()
        if now - t_keep >= 1.0:
            t_keep = now
            for p in paths:
                p.keepalive()
        for p in paths:
            s = st[p.name]
            if isinstance(p, MavlinkPath) and p.heard and not air_heard:
                air_heard = True
                say("mavlink: the air unit is answering")
            for msg in p.recv():
                op = msg.get("op")
                if not s["connected"] and op is not None:
                    s["connected"] = True
                    say(f"[{p.name}] ground station connected")
                if op == "leader":
                    if mode != "teleop":
                        s["ignored"] += 1
                        if s["ignored"] == 1:
                            say(f"[{p.name}] leader frames arriving outside teleop mode -- ignored")
                        continue
                    n = msg["n"]
                    if s["last_n"] is not None and n > s["last_n"] + 1:
                        s["lost"] += n - s["last_n"] - 1
                    if s["last_n"] is None or n > s["last_n"]:
                        s["last_n"] = n
                    s["rx"] += 1
                    s["win_rx"] += 1
                    s["q"], s["t_frame"] = msg["q"], now
                    if s["stalled"]:
                        s["stalled"] = False
                        say(f"[{p.name}] leader stream back -- arm would follow again")
                    if n % ECHO_EVERY == 0:
                        p.send(dict(op="echo", n=n))
                elif "seq" in msg:
                    if msg["seq"] not in s["taken"]:  # a resend of a taken command is only re-acked
                        s["taken"].add(msg["seq"])
                        if msg["op"] == "mode" and msg["mode"] != mode:
                            mode = msg["mode"]
                            if mode == "teleop":
                                selected = None
                                for x in st.values():
                                    x.update(last_n=None, rx=0, lost=0, win_rx=0, t_frame=now, stalled=False)
                                say(f"[{p.name}] MODE -> TELEOP: target released, the arm follows the leader arm")
                            else:
                                say(f"[{p.name}] MODE -> AUTO: leader ignored; "
                                    + "; ".join(f"{k}: {x['rx']} frames, {x['lost']} lost" for k, x in st.items()))
                                for k, x in st.items():
                                    p_ = next(q for q in paths if q.name == k)
                                    p_.send(dict(op="stats", rx=x["rx"], lost=x["lost"]))
                        elif msg["op"] in ("select_id", "select_at") and mode == "teleop":
                            say(f"[{p.name}] {describe(msg)} -- ignored in teleop mode")
                        else:
                            if msg["op"] == "select_id":
                                selected = f"#{msg['id']}"
                            elif msg["op"] == "select_at":
                                selected = "the circle nearest the click"
                            elif msg["op"] in ("release", "home"):
                                selected = None
                            say(f"[{p.name}] {describe(msg)}  (seq {msg['seq']})"
                                + (f"  -> following {selected}" if selected else ""))
                    p.send(dict(op="ack", seq=msg["seq"], result="ok"))
        if mode == "teleop":
            for p in paths:
                s = st[p.name]
                if s["t_frame"] is not None and now - s["t_frame"] > STALL_S and not s["stalled"]:
                    s["stalled"] = True
                    say(f"[{p.name}] leader stream stalled > {STALL_S * 1000:.0f} ms -- arm would HOLD")
            if now - t_report >= 1.0:
                t_report = now
                for p in paths:
                    s = st[p.name]
                    if s["rx"] == 0:
                        continue
                    total = s["rx"] + s["lost"]
                    q = " ".join(f"{j}={x:+.1f}" for j, x in zip(SHORT, s["q"]))
                    say(f"[{p.name}] leader {s['win_rx']:2d} Hz  lost {s['lost']}/{total} "
                        f"({100 * s['lost'] / max(total, 1):.1f}%)  {q}")
                    s["win_rx"] = 0
                    p.send(dict(op="stats", rx=s["rx"], lost=s["lost"]))


# --- ground side

class SimLeader:
    """Smooth, plausible SO-101 leader motion (deg; gripper 0-100)."""

    def __init__(self):
        self.t0 = time.time()

    def read(self):
        t = time.time() - self.t0
        w = lambda f, phase=0.0: math.sin(2 * math.pi * f * t + phase)
        return [25 * w(0.10), -20 + 15 * w(0.13, 1), 30 + 20 * w(0.11, 2), 15 * w(0.17, 3),
                40 * w(0.07, 4), 30 + 25 * w(0.25)]


class RealLeader:
    def __init__(self, port, leader_id, calib_dir=None):
        from pathlib import Path
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        self.arm = SO101Leader(SO101LeaderConfig(port=port, id=leader_id,
                                                 calibration_dir=Path(calib_dir) if calib_dir else None))
        self.arm.connect(calibrate=False)

    def read(self):
        a = self.arm.get_action()
        return [float(a[f"{j}.pos"]) for j in JOINTS]


SCENARIO = [  # (t s, typed command)
    (0.0, "s 2"), (3.0, "c 0.62 0.41"), (6.0, "t"), (16.0, "a"), (18.0, "h"), (21.0, "q")]


def ground(args):
    paths = open_paths(args.path, "ground", robot_ip=args.robot_ip, udp_port=args.udp_port)
    leader = (RealLeader(args.leader_port, args.leader_id, args.leader_calib_dir)
              if args.leader_port else SimLeader())
    print(f"ground: {', '.join(p.name + ' -> ' + '%s:%d' % p.dest for p in paths)}; leader arm: "
          f"{'real on ' + args.leader_port if args.leader_port else 'simulated'} at {args.rate:.0f} Hz. "
          + ("Running the scenario." if args.scenario else "Type a command + Enter (see --help)."), flush=True)

    seq, pending = 0, {}        # (path, seq) -> [msg, t_first, t_last, sends]
    cmd_rtt = {p.name: [] for p in paths}
    cmd_lost = {p.name: 0 for p in paths}
    resends = {p.name: 0 for p in paths}
    echo_rtt = {p.name: [] for p in paths}
    robot_stats = {p.name: None for p in paths}
    teleop, n, t_frames, t_stream = False, 0, {}, 0.0
    sent_frames = 0
    t0 = t_keep = t_report = time.time()
    script = list(SCENARIO) if args.scenario else []
    inputs = [] if args.scenario else [sys.stdin]  # dropped at EOF

    def command(op, **fields):
        nonlocal seq
        seq += 1
        now = time.time()
        for p in paths:
            msg = dict(op=op, seq=seq, **fields)
            p.send(msg)
            pending[(p.name, seq)] = [msg, now, now, 1]
            if p.error:
                say(f"[{p.name}] send failed: {p.error}"
                    + ("  (route to 192.168.144.0/24? see --help)" if p.name == "udp" else ""))
        say(f"sent  {describe(dict(op=op, **fields))}  (seq {seq})")

    def typed(line):
        nonlocal teleop
        words = line.split()
        if not words:
            return True
        k = words[0]
        try:
            if k == "s":
                command("select_id", id=int(words[1]))
            elif k == "c":
                command("select_at", u=float(words[1]), v=float(words[2]))
            elif k == "r":
                command("release")
            elif k == "h":
                command("home")
            elif k == "t":
                command("mode", mode="teleop")
                teleop = True
            elif k == "a":
                command("mode", mode="auto")
                teleop = False
            elif k == "q":
                return False
            else:
                say(f"unknown command {line!r} (see --help)")
        except (IndexError, ValueError):
            say(f"bad arguments in {line!r} (see --help)")
        return True

    try:
        running = True
        while running:
            ready, _, _ = select.select([p.sock for p in paths] + inputs, [], [], 0.005)
            now = time.time()
            if now - t_keep >= 0.5:
                t_keep = now
                for p in paths:
                    p.keepalive()
            while script and now - t0 >= script[0][0]:
                running = typed(script.pop(0)[1]) and running
            if sys.stdin in ready:
                line = sys.stdin.readline()
                if not line:
                    inputs = []
                else:
                    running = typed(line.strip()) and running
            # leader arm stream
            if teleop and now - t_stream >= 1.0 / args.rate:
                t_stream = now if now - t_stream > 2.0 / args.rate else t_stream + 1.0 / args.rate
                n += 1
                q = leader.read()
                for p in paths:
                    p.send(dict(op="leader", n=n, q=[round(x, 1) for x in q]))
                t_frames[n] = now
                t_frames.pop(n - 10 * ECHO_EVERY, None)
                sent_frames += 1
            # resend unacked commands
            for key, entry in list(pending.items()):
                msg, t_first, t_last, sends = entry
                if now - t_first > GIVE_UP_S:
                    del pending[key]
                    cmd_lost[key[0]] += 1
                    say(f"[{key[0]}] NO ACK for {describe(msg)} (seq {key[1]}) after {sends} sends")
                elif now - t_last >= RESEND_S:
                    entry[2], entry[3] = now, sends + 1
                    resends[key[0]] += 1
                    next(p for p in paths if p.name == key[0]).send(msg)
            # replies
            for p in paths:
                for msg in p.recv():
                    op = msg.get("op")
                    if op == "ack":
                        entry = pending.pop((p.name, msg["seq"]), None)
                        if entry is not None:
                            cmd_rtt[p.name].append(max(0.0, now - entry[1]))
                            say(f"[{p.name}] ack   {describe(entry[0])}  (seq {msg['seq']}): {msg['result']}  "
                                f"round trip {cmd_rtt[p.name][-1] * 1000:.0f} ms"
                                + (f"  ({entry[3]} sends)" if entry[3] > 1 else ""))
                    elif op == "echo" and msg["n"] in t_frames:
                        echo_rtt[p.name].append(max(0.0, now - t_frames[msg["n"]]))
                    elif op == "stats":
                        robot_stats[p.name] = (msg["rx"], msg["lost"])
            if teleop and now - t_report >= 1.0:
                t_report = now
                parts = []
                for p in paths:
                    rs, er = robot_stats[p.name], echo_rtt[p.name]
                    parts.append(f"{p.name}: robot got {rs[0] if rs else 0}"
                                 + (f", rtt {er[-1] * 1000:.0f} ms" if er else ", no echo yet"))
                say(f"leader -> {sent_frames} frames sent  |  " + "  |  ".join(parts))
    except KeyboardInterrupt:
        pass

    def ms(xs):
        xs = sorted(xs)
        return (f"median {xs[len(xs) // 2] * 1000:.0f} ms, p95 {xs[int(0.95 * (len(xs) - 1))] * 1000:.0f} ms, "
                f"max {xs[-1] * 1000:.0f} ms") if xs else "-"

    print(f"\n=== summary ({time.time() - t0:.1f} s, seq 1-{seq}) ===")
    for p in paths:
        acked, lost = len(cmd_rtt[p.name]), cmd_lost[p.name]
        print(f"{p.name}:")
        print(f"  commands     {acked}/{seq} acked, {lost} never acked, {resends[p.name]} resends;  "
              f"round trip {ms(cmd_rtt[p.name])}")
        rs = robot_stats[p.name]
        if sent_frames:
            got = f"robot got {rs[0]}, lost {rs[1]}" if rs else "no report from the robot"
            print(f"  leader arm   {sent_frames} frames sent at {args.rate:.0f} Hz, {got};  "
                  f"echo round trip {ms(echo_rtt[p.name])}")
        if acked == 0 and seq:
            print("  -> this path does not get through")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="side", required=True)
    r = sub.add_parser("robot", help="run on the robot computer (Ethernet to the air unit)")
    g = sub.add_parser("ground", help="run on the ground computer (USB tethered to the ground unit)")
    for sp in (r, g):
        sp.add_argument("--path", choices=("both", "udp", "mavlink"), default="both")
        sp.add_argument("--udp-port", type=int, default=UDP_PORT)
    g.add_argument("--robot-ip", default="192.168.144.20")
    g.add_argument("--scenario", action="store_true",
                   help="run the scripted session: select #2, click, 10 s of teleop, auto, home")
    g.add_argument("--rate", type=float, default=30.0, help="leader arm stream rate in teleop mode (Hz)")
    g.add_argument("--leader-port", default=None, help="read a real SO-101 leader arm on this port")
    g.add_argument("--leader-id", default="my_awesome_leader_arm")
    g.add_argument("--leader-calib-dir", default=None,
                   help="directory with <leader-id>.json (default: LeRobot's calibration cache)")
    args = p.parse_args()
    robot(args) if args.side == "robot" else ground(args)


if __name__ == "__main__":
    main()
