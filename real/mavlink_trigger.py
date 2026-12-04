"""Start/stop requests from the flight controller (e.g. a Cube Orange) over
MAVLink, for running legacy/visual_servo.py on a companion computer.

Two trigger sources (pick one):
  RC switch  (--rc-channel N, default 8): servo while RC channel N is above
             --rc-threshold (PWM, us). Works the same on ArduPilot and PX4; the
             RC_CHANNELS stream is requested at 10 Hz whenever the link comes up.
  command    (--rc-channel 0): MAV_CMD_USER_1 (31010) sent to this component,
             param1 = 1 to start, 0 to stop. Answered with COMMAND_ACK.

Fail-safe: the request reads as "stop" whenever no autopilot HEARTBEAT (or, in
RC mode, no RC_CHANNELS) has arrived for --timeout-s, so a dropped link sends
the arm home just like a stop.

Check the link on its own (prints every change of the request):
    python -m real.mavlink_trigger [DEVICE] [--mavlink-baud 921600] [--rc-channel 8]
"""

import argparse
import os
import threading
import time

# MAVLink 2 (what ArduPilot and PX4 speak); pymavlink picks the protocol at import.
os.environ.setdefault("MAVLINK20", "1")
try:
    from pymavlink import mavutil
except ImportError:  # only needed with a trigger; visual_servo.py runs without it
    mavutil = None

mavlink = mavutil.mavlink if mavutil else None
# The VIO stack exclusively owns this FTDI cable and its /dev/ttyUSB* alias.
# The arm must be given its own serial port or network endpoint explicitly.
VIO_FC_PORT = "/dev/serial/by-id/usb-FTDI_TTL232R-3V3_FTGNUI4Q-if00-port0"
FC_PORT = os.environ.get("ARM_MAVLINK_URL", "").strip()
RC_UNUSED = 65535  # chanN_raw value for a channel the receiver doesn't provide


def validate_arm_mavlink_device(device):
    """Refuse the flight-controller link reserved for the VIO pipeline."""
    if not device:
        raise ValueError(
            "No arm MAVLink endpoint configured. Set ARM_MAVLINK_URL or pass "
            "--mavlink using the arm's separate UART/UDP connection."
        )
    if device == VIO_FC_PORT:
        raise RuntimeError(f"{device} is reserved exclusively for VIO")
    if not device.startswith(("udp", "tcp")):
        try:
            if os.path.realpath(device) == os.path.realpath(VIO_FC_PORT):
                raise RuntimeError(
                    f"{device} resolves to the flight-controller port reserved exclusively for VIO"
                )
        except OSError:
            pass
    return device


class MavlinkTrigger:
    """Reads the flight controller on a background thread; poll() returns the
    current request: (active, why)."""

    def __init__(self, device, baud=921600, rc_channel=None, rc_threshold=1700, timeout_s=2.0,
                 source_system=1, source_component=192):
        # 192: MAV_COMP_ID_ONBOARD_COMPUTER2. 191 belongs to the VIO GPS bridge, which
        # talks to the same autopilot (sysid 1) on another port.
        if mavutil is None:
            raise ImportError("the flight-controller trigger needs pymavlink: pip install pymavlink")
        device = validate_arm_mavlink_device(device)
        self.rc_channel, self.rc_threshold, self.timeout_s = rc_channel, rc_threshold, timeout_s
        self.conn = mavutil.mavlink_connection(device, baud=baud, source_system=source_system,
                                               source_component=source_component, autoreconnect=True)
        self._requested, self._why = False, "waiting for a start request"
        self._last_hb = self._last_rc = -float("inf")  # time.monotonic() of the last one received
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def poll(self):
        now = time.monotonic()
        if now - self._last_hb > self.timeout_s:
            return False, "no heartbeat from the flight controller"
        if self.rc_channel and now - self._last_rc > self.timeout_s:
            return False, "no RC_CHANNELS from the flight controller"
        return self._requested, self._why

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.conn.close()

    def _run(self):
        last_sent = -float("inf")
        while not self._stop.is_set():
            try:
                now = time.monotonic()
                if now - last_sent >= 1.0:
                    # Our own heartbeat: makes the autopilot route messages to us, and
                    # shows the companion in the ground station.
                    self.conn.mav.heartbeat_send(mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                                                 mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                    last_sent = now
                msg = self.conn.recv_match(blocking=True, timeout=0.2)
                if msg is not None:
                    self._handle(msg)
            except Exception as e:  # serial unplugged etc.: keep retrying, poll() fails safe
                print(f"mavlink: {e!r} -- retrying")
                time.sleep(1.0)

    def _handle(self, msg):
        kind = msg.get_type()
        if kind == "HEARTBEAT":
            if msg.get_srcComponent() != mavlink.MAV_COMP_ID_AUTOPILOT1 or msg.type == mavlink.MAV_TYPE_GCS:
                return
            now = time.monotonic()
            if now - self._last_hb > self.timeout_s:  # (re)connected
                if self.rc_channel:
                    # Ask for RC_CHANNELS at 10 Hz in case this port doesn't stream it by default.
                    self.conn.mav.command_long_send(
                        msg.get_srcSystem(), msg.get_srcComponent(), mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                        0, mavlink.MAVLINK_MSG_ID_RC_CHANNELS, 100_000, 0, 0, 0, 0, 0)
                else:
                    # A start from before the dropout (or a flight-controller reboot) is
                    # stale: wait for a fresh one rather than resume on our own.
                    self._requested, self._why = False, "link restored, waiting for a start request"
            self._last_hb = now
        elif kind == "RC_CHANNELS" and self.rc_channel:
            pwm = getattr(msg, f"chan{self.rc_channel}_raw")
            self._last_rc = time.monotonic()
            self._requested = pwm != RC_UNUSED and pwm > self.rc_threshold
            self._why = f"RC{self.rc_channel}={pwm}"
        elif kind == "COMMAND_LONG" and not self.rc_channel and msg.command == mavlink.MAV_CMD_USER_1:
            if (msg.target_system not in (0, self.conn.source_system)
                    or msg.target_component not in (0, self.conn.source_component)):
                return
            self._requested = msg.param1 >= 0.5
            self._why = f"MAV_CMD_USER_1 param1={msg.param1:g}"
            self.conn.mav.command_ack_send(msg.command, mavlink.MAV_RESULT_ACCEPTED, 0, 0,
                                           msg.get_srcSystem(), msg.get_srcComponent())


def add_trigger_args(p):
    """The trigger's command-line options, shared with legacy/visual_servo.py."""
    p.add_argument("--mavlink-baud", type=int, default=921600, help="serial baud rate of the MAVLink port")
    p.add_argument("--rc-channel", type=int, default=8,
                   help="trigger on this RC channel (1-18); 0 = MAV_CMD_USER_1 command mode instead")
    p.add_argument("--rc-threshold", type=int, default=1700,
                   help="RC mode: servo while the channel's PWM (us) is above this")
    p.add_argument("--timeout-s", type=float, default=2.0,
                   help="treat the request as 'stop' after this long without messages from the "
                        "flight controller")


def trigger_from_args(device, args):
    return MavlinkTrigger(device, baud=args.mavlink_baud, rc_channel=args.rc_channel or None,
                          rc_threshold=args.rc_threshold, timeout_s=args.timeout_s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("device", nargs="?", default=FC_PORT or None,
                   help="MAVLink connection: serial device or pymavlink URL "
                        "(udpin:0.0.0.0:14550); required unless ARM_MAVLINK_URL is set")
    add_trigger_args(p)
    args = p.parse_args()
    if not args.device:
        p.error("provide the arm's separate MAVLink endpoint; the VIO FTDI port is reserved")

    trigger = trigger_from_args(args.device, args)
    print(f"listening on {args.device} -- Ctrl-C to quit")
    last = None
    try:
        while True:
            active, why = trigger.poll()
            if active != last:
                print(f"{'START' if active else 'stop '}  ({why})")
                last = active
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        trigger.close()


if __name__ == "__main__":
    main()
