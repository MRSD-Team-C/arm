"""Command link between the ground station and real.visual_servo (remote mode).

The control loop stays on the robot computer (Jetson); the link only carries
small commands up and a small status dict down, so its latency or losses never
reach the servo loop. Video goes separately (real.video_stream).

Commands (Command.op):
  heartbeat    sent by the ground station every heartbeat_s; the robot side
               stops the arm when it stops hearing them (link_ok())
  start        allow the arm to move: targets can be selected from now on
  stop         release the target, return home now, and refuse targets until
               the next start
  select_at    follow the circle at the normalized image point (u, v), 0-1 --
               a click, not an ID, so the ground side needs no detection
               metadata, only the video: the robot picks the nearest circle
               and highlights it in the video
  select_id    follow circle #id
  release      stop following (the arm holds, then returns home); still started
  home         same as stop (kept for older ground stations)
  reset_wall   drop the wall estimate (like `w` in the video window)
  mode         "teleop": the arm follows the leader arm (real.teleop); "auto":
               back to target following (only while started)
  grid         real.tag_servo's target grid: spacing_mm, radius_mm and/or half
               (grid points each side of the tag), like its window's trackbars

Leader frames (op "leader") are the exception: the SO-101 leader arm's joint
angles (deg; gripper 0-100), streamed by the ground station at ~30 Hz. They
are fire-and-forget -- no seq, no ack, no resend: a lost frame is superseded
by the next one. Each carries a counter n, and the robot side keeps only the
newest (leader()), so a late, reordered frame never moves the arm backwards.

Log records (robot -> ground, send_log): the robot's run log (rod_servo's plan log:
plans, targets, states, perf), for the ground station to save (--record) so nothing
needs storing or copying on the robot. Each datagram carries one record with lid
(random per robot run) and n (counting up); the robot keeps it until the ground
side's heartbeat acks it (log_ack: every n up to it received) and resends it every
LOG_RESEND_S until then (keeping LOG_KEEP at most). The run's header record goes out
again to every new ground station session.

Reliability: every command carries (sid, seq) -- sid is random per ground
station run, seq counts up. The ground side resends a command until its seq
comes back in the status' "ack" (or gives up after give_up_s); the robot side
drops repeats of a (sid, seq) it already took.

Transports implement two duck-typed interfaces, so a different link (e.g.
MAVLink over Herelink) is a drop-in replacement registered in open_*_link():

  robot side:   poll() -> [Command]   new commands since the last call (no heartbeats,
                                      no leader frames)
                send_log(rec, header=False)   one log record, delivered reliably
                leader() -> LeaderFrame | None   newest leader frame (None before the first)
                ack(seq, result)      record the outcome of a command for the next status
                send_status(dict)     send status (+ "ack": {seq: result}) to the ground station
                link_ok(now) -> bool  heard from the ground station within link_timeout_s
                close()
  ground side:  send(op, **fields) -> seq
                send_leader(q)        one leader frame (fire-and-forget, any thread)
                tick(now)             resend unacked commands, send heartbeats
                poll_status() -> dict | None   latest status (None before the first); log
                                      records go to log_sink(rec) (if set) as they arrive
                status_time           time the latest status arrived (None before the first)
                pending() -> {seq: Command}    commands sent but not acked yet
                results               {seq: result} of acked (or "timeout") commands
                close()

Only UDP (one JSON object per datagram) is implemented: it works over any IP
network -- LAN / WiFi, or a radio that carries Ethernet.

    python -m real.remote_link     # loopback self-test, no hardware
"""

import json
import math
import random
import socket
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass

OPS = ("heartbeat", "start", "stop", "select_at", "select_id", "release", "home", "reset_wall", "mode",
       "grid")
MODES = ("auto", "teleop")
# grid fields: (name, type, min, max) -- the ranges of real.tag_servo's trackbars
GRID_FIELDS = (("spacing_mm", float, 1.0, 300.0), ("radius_mm", float, 0.0, 100.0), ("half", int, 0, 8))
LEADER_JOINTS = 6  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
MAX_DATAGRAM = 8192
LOG_RESEND_S = 0.5   # an unacked log record is sent again this often
LOG_KEEP = 4000      # unacked log records kept at most (oldest dropped)
LOG_BURST = 50       # resends per send_status at most


@dataclass
class Command:
    op: str
    seq: int = 0
    sid: int = 0               # ground station session, random per run
    u: float | None = None     # select_at: normalized column, 0 (left) - 1 (right)
    v: float | None = None     # select_at: normalized row, 0 (top) - 1 (bottom)
    id: int | None = None      # select_id
    mode: str | None = None    # mode: "auto" | "teleop"
    spacing_mm: float | None = None  # grid: lattice spacing
    radius_mm: float | None = None   # grid: acceptance-disk radius
    half: int | None = None          # grid: points each side of the tag (2 -> 5x5)
    log_ack: int | None = None       # heartbeat: log records received, every n up to this

    def to_json(self):
        return json.dumps({k: val for k, val in asdict(self).items() if val is not None})

    @classmethod
    def from_json(cls, data):
        """Parse and validate one message. Raises ValueError if it is not a valid command."""
        msg = parse_message(data)
        if not isinstance(msg, cls):
            raise ValueError(f"not a command: {data!r}")
        return msg


@dataclass
class LeaderFrame:
    q: list                    # joint angles, deg (gripper 0-100), in LEADER_JOINTS order
    n: int = 0                 # counts up per frame within a ground station session
    sid: int = 0
    t: float | None = None     # arrival time on the robot side (not sent)


def parse_message(data):
    """Parse and validate one datagram: a Command or a LeaderFrame. Raises ValueError otherwise."""
    try:
        d = json.loads(data)
        if d["op"] == "leader":
            q = [float(x) for x in d["q"]]
            if len(q) != LEADER_JOINTS or not all(math.isfinite(x) for x in q):
                raise ValueError(f"leader frame needs {LEADER_JOINTS} finite angles")
            return LeaderFrame(q=q, n=int(d["n"]), sid=int(d.get("sid", 0)))
        cmd = Command(op=d["op"], seq=int(d.get("seq", 0)), sid=int(d.get("sid", 0)))
        if cmd.op not in OPS:
            raise ValueError(f"unknown op {cmd.op!r}")
        if cmd.op == "heartbeat" and d.get("log_ack") is not None:
            cmd.log_ack = int(d["log_ack"])
        if cmd.op == "select_at":
            cmd.u, cmd.v = float(d["u"]), float(d["v"])
            if not (0.0 <= cmd.u <= 1.0 and 0.0 <= cmd.v <= 1.0):
                raise ValueError(f"select_at outside the image: ({cmd.u}, {cmd.v})")
        elif cmd.op == "select_id":
            cmd.id = int(d["id"])
        elif cmd.op == "mode":
            cmd.mode = d["mode"]
            if cmd.mode not in MODES:
                raise ValueError(f"unknown mode {cmd.mode!r}")
        elif cmd.op == "grid":
            for name, kind, lo, hi in GRID_FIELDS:
                if d.get(name) is not None:
                    val = kind(d[name])
                    if not lo <= val <= hi:  # also catches NaN
                        raise ValueError(f"grid {name} {val} outside {lo}-{hi}")
                    setattr(cmd, name, val)
            if cmd.spacing_mm is None and cmd.radius_mm is None and cmd.half is None:
                raise ValueError("grid needs spacing_mm, radius_mm or half")
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as e:
        raise ValueError(f"bad message {data!r}: {e}") from e
    return cmd


def _udp_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    return sock


class UdpCommandServer:
    """Robot side of the UDP link: listens on `port`, replies to whoever sent last.

    Meant for one ground station at a time: messages from a second one would
    keep switching the session, and resends could then be taken twice.
    """

    def __init__(self, port, link_timeout_s=3.0, host="0.0.0.0", keep_acks=32):
        self.sock = _udp_socket()
        self.sock.bind((host, port))
        self.port = self.sock.getsockname()[1]
        self.link_timeout_s = link_timeout_s
        self.keep_acks = keep_acks
        self.peer = None           # (host, port) of the ground station that sent last
        self.last_heard = None     # time of its last message, None before the first
        self._sid = None           # its session; a new one (restarted ground station) resets _taken
        self._taken = set()        # seqs of the current session already returned by poll()
        self._acks = OrderedDict()  # seq -> result, the most recent keep_acks
        self._leader = None        # newest LeaderFrame of the current session
        self._lid = random.getrandbits(31)   # this run's log
        self._log_n = 0
        self._log_out = OrderedDict()   # n -> [datagram, last sent]: log records not acked yet
        self._log_header, self._log_header_n = None, None   # sent again to each new session

    def send_log(self, rec, header=False):
        """Queue one log record (a JSON-able dict) for the ground station, sent now if one
        is connected and again until acked. header: the run's first record, which every
        later ground station session gets too."""
        self._log_n += 1
        if header:
            self._log_header, self._log_header_n = rec, self._log_n
        data = json.dumps(dict(lid=self._lid, log_n=self._log_n, rec=rec)).encode("utf-8")
        if len(data) > MAX_DATAGRAM:
            print(f"remote: log record {rec.get('kind')} too big ({len(data)} B), not sent")
            return
        self._log_out[self._log_n] = entry = [data, 0.0]
        while len(self._log_out) > LOG_KEEP:
            self._log_out.popitem(last=False)
        self._tx_log(entry, time.time())

    def _tx_log(self, entry, now):
        if self.peer is None:
            return
        try:
            self.sock.sendto(entry[0], self.peer)
            entry[1] = now
        except OSError:
            pass  # kept: sent again later

    def poll(self):
        cmds = []
        while True:
            try:
                data, addr = self.sock.recvfrom(MAX_DATAGRAM)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:  # e.g. ICMP port unreachable from a reply to a closed peer
                continue
            try:
                cmd = parse_message(data.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as e:
                print(f"remote: ignoring {e}")
                continue
            self.peer, self.last_heard = addr, time.time()
            if cmd.sid != self._sid:
                self._sid, self._taken = cmd.sid, set()
                self._acks.clear()
                self._leader = None
                if self._log_header is not None and self._log_header_n not in self._log_out:
                    self.send_log(self._log_header, header=True)   # the new session's file starts with it too
            if isinstance(cmd, LeaderFrame):
                if self._leader is None or cmd.n > self._leader.n:  # else late / reordered
                    cmd.t, self._leader = self.last_heard, cmd
                continue
            if cmd.op == "heartbeat":
                if cmd.log_ack is not None:
                    while self._log_out and next(iter(self._log_out)) <= cmd.log_ack:
                        self._log_out.popitem(last=False)
                continue
            if cmd.seq in self._taken:
                continue  # a resend: our ack hasn't reached the ground station yet
            self._taken.add(cmd.seq)
            cmds.append(cmd)
        return cmds

    def leader(self):
        return self._leader

    def ack(self, seq, result):
        self._acks[seq] = result
        self._acks.move_to_end(seq)
        while len(self._acks) > self.keep_acks:
            self._acks.popitem(last=False)

    def send_status(self, status):
        if self.peer is None:
            return
        msg = dict(status, ack={str(seq): res for seq, res in self._acks.items()})
        try:
            self.sock.sendto(json.dumps(msg).encode("utf-8"), self.peer)
        except OSError as e:
            print(f"remote: status not sent: {e}")
        now, sent = time.time(), 0
        for entry in self._log_out.values():   # unacked log records
            if sent >= LOG_BURST:
                break
            if now - entry[1] >= LOG_RESEND_S:
                self._tx_log(entry, now)
                sent += 1

    def link_ok(self, now=None):
        now = time.time() if now is None else now
        return self.last_heard is not None and now - self.last_heard <= self.link_timeout_s

    def close(self):
        self.sock.close()


class UdpGroundClient:
    """Ground side of the UDP link: sends to (host, port), reads status replies."""

    def __init__(self, host, port, heartbeat_s=0.5, resend_s=0.3, give_up_s=3.0):
        self.sock = _udp_socket()
        self.sock.connect((host, port))
        self.heartbeat_s, self.resend_s, self.give_up_s = heartbeat_s, resend_s, give_up_s
        self.sid = random.getrandbits(31)
        self.results = {}          # seq -> result ("timeout" if never acked)
        self.status, self.status_time = None, None
        self._seq = 0
        self._pending = {}         # seq -> [Command, first sent, last sent]
        self._t_heartbeat = 0.0
        self._leader_n = 0
        self.log_sink = None       # called with each new log record from the robot
        self._log_lid, self._log_ack, self._log_got = None, 0, set()   # got: received past log_ack

    def _tx(self, cmd):
        self._tx_raw(cmd.to_json())

    def _tx_raw(self, text):
        try:
            self.sock.send(text.encode("utf-8"))
        except OSError:
            pass  # robot side not up yet / unreachable: the resend or heartbeat retries

    def send_leader(self, q):
        self._leader_n += 1
        self._tx_raw(json.dumps(dict(op="leader", sid=self.sid, n=self._leader_n,
                                     q=[round(float(x), 2) for x in q])))

    def send(self, op, **fields):
        self._seq += 1
        cmd = Command(op, self._seq, self.sid, **fields)
        now = time.time()
        self._pending[cmd.seq] = [cmd, now, now]
        self._tx(cmd)
        return cmd.seq

    def tick(self, now=None):
        now = time.time() if now is None else now
        if now - self._t_heartbeat >= self.heartbeat_s:
            self._t_heartbeat = now
            self._tx(Command("heartbeat", 0, self.sid, log_ack=self._log_ack))
        for seq, entry in list(self._pending.items()):
            cmd, t_first, t_last = entry
            if now - t_first > self.give_up_s:
                del self._pending[seq]
                self.results[seq] = "timeout"
            elif now - t_last >= self.resend_s:
                entry[2] = now
                self._tx(cmd)

    def poll_status(self):
        while True:
            try:
                data = self.sock.recv(MAX_DATAGRAM)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:  # ICMP port unreachable: nothing listening on the robot side
                continue
            try:
                status = json.loads(data.decode("utf-8"))
                if "log_n" in status:
                    self._take_log(int(status["lid"]), int(status["log_n"]), status["rec"])
                    continue
                acks = {int(seq): res for seq, res in status.pop("ack", {}).items()}
            except (ValueError, UnicodeDecodeError, AttributeError, KeyError, TypeError):
                continue
            self.status, self.status_time = status, time.time()
            for seq, res in acks.items():
                if self._pending.pop(seq, None) is not None:
                    self.results[seq] = res
        return self.status

    def _take_log(self, lid, n, rec):
        if lid != self._log_lid:   # a new robot run: its records count from 1
            self._log_lid, self._log_ack, self._log_got = lid, 0, set()
        if n <= self._log_ack or n in self._log_got:
            return   # a resend of one we have
        self._log_got.add(n)
        while self._log_ack + 1 in self._log_got:
            self._log_ack += 1
            self._log_got.discard(self._log_ack)
        if self._log_got and len(self._log_got) > LOG_KEEP:   # the robot dropped some: move on
            self._log_ack = min(self._log_got) - 1
        if self.log_sink is not None:
            self.log_sink(rec)

    def pending(self):
        return {seq: entry[0] for seq, entry in self._pending.items()}

    def close(self):
        self.sock.close()


def open_command_link(spec, link_timeout_s=3.0):
    """Robot side link from a spec: "udp:PORT" or "udp:HOST:PORT" (HOST = interface to bind)."""
    kind, _, rest = spec.partition(":")
    if kind == "udp":
        host, _, port = rest.rpartition(":")
        return UdpCommandServer(int(port), link_timeout_s, host=host or "0.0.0.0")
    raise ValueError(f"unknown link {spec!r} (expected udp:PORT)")


def open_ground_link(spec):
    """Ground side link from a spec: "udp:HOST:PORT" (the robot computer's address)."""
    kind, _, rest = spec.partition(":")
    if kind == "udp":
        host, _, port = rest.rpartition(":")
        if not host:
            raise ValueError(f"{spec!r}: the ground side needs the robot's address, udp:HOST:PORT")
        return UdpGroundClient(host, int(port))
    raise ValueError(f"unknown link {spec!r} (expected udp:HOST:PORT)")


def _self_test():
    def settle():
        time.sleep(0.05)  # let loopback datagrams arrive

    server = UdpCommandServer(0, link_timeout_s=1.0, host="127.0.0.1")
    client = UdpGroundClient("127.0.0.1", server.port, resend_s=0.1, give_up_s=1.0)
    assert not server.link_ok(), "link up before any message"

    # heartbeat brings the link up; it is not returned as a command
    client.tick()
    settle()
    assert server.poll() == [] and server.link_ok()
    assert not server.link_ok(time.time() + 1.5), "link still up after the timeout"

    # a command round trip, with a resend that must be dropped as a repeat
    seq = client.send("select_at", u=0.25, v=0.75)
    client.tick(time.time() + 0.2)
    settle()
    cmds = server.poll()
    assert [(c.op, c.seq, c.u, c.v) for c in cmds] == [("select_at", seq, 0.25, 0.75)], cmds
    assert seq in client.pending()
    server.ack(seq, "ok")
    server.send_status({"selected": 3})
    settle()
    assert client.poll_status() == {"selected": 3}
    assert client.pending() == {} and client.results[seq] == "ok"

    # malformed and out-of-range messages are ignored
    raw = _udp_socket()
    raw.sendto(b"not json", ("127.0.0.1", server.port))
    raw.sendto(b'{"op": "select_at", "seq": 9, "u": 2, "v": 0}', ("127.0.0.1", server.port))
    raw.sendto(b'{"op": "fly", "seq": 10}', ("127.0.0.1", server.port))
    raw.close()
    settle()
    assert server.poll() == []

    # a restarted ground station (new sid) starts at seq 1 again and must not be dropped
    client2 = UdpGroundClient("127.0.0.1", server.port)
    seq2 = client2.send("release")
    settle()
    assert [(c.op, c.seq) for c in server.poll()] == [("release", seq2)]

    # mode commands; leader frames are not commands, and only the newest one is kept
    seq4 = client2.send("mode", mode="teleop")
    client2.send_leader([1, 2, 3, 4, 5, 60])
    client2.send_leader([2, 3, 4, 5, 6, 70])
    settle()
    assert [(c.op, c.mode) for c in server.poll()] == [("mode", "teleop")]
    frame = server.leader()
    assert frame.n == 2 and frame.q == [2, 3, 4, 5, 6, 70] and frame.t is not None, frame
    raw = _udp_socket()
    for bad in (b'{"op": "leader", "n": 1, "sid": %d, "q": [1, 2, 3, 4, 5, 6]}' % client2.sid,  # older
                b'{"op": "leader", "n": 9, "sid": %d, "q": [1, 2, 3]}' % client2.sid,         # short
                b'{"op": "leader", "n": 9, "sid": %d, "q": [1, 2, 3, 4, 5, NaN]}' % client2.sid,
                b'{"op": "mode", "seq": 99, "sid": %d, "mode": "fly"}' % client2.sid):
        raw.sendto(bad, ("127.0.0.1", server.port))
    raw.close()
    settle()
    assert server.poll() == [] and server.leader().n == 2
    server.ack(seq4, "ok")
    # grid settings: any subset of the fields, each within its range
    client2.send("grid", spacing_mm=40.0)
    client2.send("grid", radius_mm=8.0, half=3)
    raw = _udp_socket()
    for bad in (b'{"op": "grid", "seq": 97, "sid": %d}' % client2.sid,                    # no field
                b'{"op": "grid", "seq": 98, "sid": %d, "half": 20}' % client2.sid,        # too big
                b'{"op": "grid", "seq": 99, "sid": %d, "spacing_mm": NaN}' % client2.sid):
        raw.sendto(bad, ("127.0.0.1", server.port))
    raw.close()
    settle()
    assert [(c.op, c.spacing_mm, c.radius_mm, c.half) for c in server.poll()] == [
        ("grid", 40.0, None, None), ("grid", None, 8.0, 3)]
    # a restarted ground station drops the old session's leader frame
    client3 = UdpGroundClient("127.0.0.1", server.port)
    client3.tick()
    settle()
    server.poll()
    assert server.leader() is None

    # log records: delivered once each, in any order, resent until acked; a new session
    # gets the header again
    got = []
    client3.log_sink = got.append
    server.send_log({"kind": "start"}, header=True)
    for i in range(5):
        server.send_log({"kind": "plan", "i": i})
    settle()
    client3.poll_status()
    assert [r["kind"] for r in got] == ["start"] + ["plan"] * 5, got
    for e in list(server._log_out.values())[:2]:
        e[1] = 0.0                    # "lost": resent with the next status
    server.send_status({})
    settle()
    client3.poll_status()
    assert len(got) == 6, "a resend was taken twice"
    client3.tick(time.time() + 1.0)   # heartbeat with the ack
    settle()
    server.poll()
    assert not server._log_out, "acked records still kept"
    client4 = UdpGroundClient("127.0.0.1", server.port)
    got4 = []
    client4.log_sink = got4.append
    client4.tick()
    settle()
    server.poll()
    settle()
    client4.poll_status()
    assert [r["kind"] for r in got4] == ["start"], got4

    # an unacked command is given up
    seq3 = client.send("home")
    client.tick(time.time() + 1.5)
    assert client.results[seq3] == "timeout" and client.pending() == {}

    for link in (server, client, client2, client3, client4):
        link.close()
    print("remote_link self-test passed")


if __name__ == "__main__":
    _self_test()
