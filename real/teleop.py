"""Leader-arm teleoperation over the ground link (real.remote_link).

Ground side: LeaderArm reads the SO-101 leader arm on the operator's computer,
and LeaderStreamer sends its joint angles to the robot as leader frames at
~30 Hz, from a thread of its own so the ground station's video never slows it.

Robot side: TeleopFollower turns the newest leader frame into the follower's
next joint command, in legacy.visual_servo's teleop mode. Both arms are
calibrated with each joint's zero at the middle of its range (LeRobot), so a
leader angle is the follower's target as is. Safety:

  - joint limits: the URDF's for the arm joints, 0-100 for the gripper
  - rate: at most step_deg per joint per tick (gripper: GRIP_STEP)
  - alignment: on entering teleop the arms may be far apart, so the follower
    first moves at align_step_deg (slow) until within ALIGN_TOL_DEG of the
    leader, and only then at step_deg
  - lag: the arm joints don't advance while the follower is more than
    max_lag_deg behind its command (a blocked gripper doesn't hold the arm)
  - stale: a leader frame older than STALE_S is not followed -- the arm holds

    python -m real.teleop          # TeleopFollower self-test, no hardware
"""

import os
import threading
import time

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
LEADER_ID = "my_awesome_leader_arm"
LEADER_CALIB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "calibration", "lerobot")
STALE_S = 0.3          # leader frame older than this: hold
ALIGN_TOL_DEG = 3.0    # aligned once every arm joint is this close to the leader
GRIP_STEP = 5.0        # max gripper change per tick (0-100 scale)
GRIP_CAP = 30.0        # driver's max_relative_target for the gripper: the most it squeezes past an object


class LeaderArm:
    """The SO-101 leader arm on this computer (LeRobot's SO101Leader, torque off)."""

    def __init__(self, port, leader_id=LEADER_ID, calib_dir=LEADER_CALIB_DIR):
        from pathlib import Path
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        self.arm = SO101Leader(SO101LeaderConfig(port=port, id=leader_id, calibration_dir=Path(calib_dir)))
        self.arm.connect(calibrate=False)

    def read(self):
        a = self.arm.get_action()
        return [float(a[f"{j}.pos"]) for j in JOINTS]

    def close(self):
        self.arm.disconnect()


class LeaderStreamer:
    """Reads `leader` and sends each reading with link.send_leader(), at `hz`, in a thread."""

    def __init__(self, leader, link, hz=30.0):
        self.leader, self.link, self.period = leader, link, 1.0 / hz
        self.q, self.t, self.error = None, None, None  # latest reading, its time, latest read error
        self.rate = 0.0                                 # frames sent per second (EMA)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        t_next = t_prev = time.time()
        while not self._stop.is_set():
            try:
                q = self.leader.read()
            except Exception as e:  # a bus read error: keep trying, the robot holds meanwhile
                self.error = str(e)
            else:
                self.link.send_leader(q)
                now = time.time()
                self.q, self.t, self.error = q, now, None
                self.rate = 0.9 * self.rate + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now
            t_next += self.period
            self._stop.wait(max(0.0, t_next - time.time()))
            t_next = max(t_next, time.time() - self.period)  # don't burst after a stall

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


class TeleopFollower:
    """Robot side: the follower's next command (deg, JOINTS order) from the newest leader frame."""

    def __init__(self, lower_deg, upper_deg, step_deg, align_step_deg, max_lag_deg, gripper=True):
        """lower_deg / upper_deg: limits of the 5 arm joints (the gripper's are 0-100).
        gripper=False (the rod arm, real.rod_teleop): all 6 are arm joints in deg, with
        their limits in lower_deg / upper_deg, the same rate and the lag check."""
        self.lower = np.append(lower_deg, 0.0) if gripper else np.array(lower_deg, float)
        self.upper = np.append(upper_deg, 100.0) if gripper else np.array(upper_deg, float)
        self.arm = slice(0, 5) if gripper else slice(0, 6)  # the joints held back by lag
        self.gripper = gripper
        self.step_deg, self.align_step_deg, self.max_lag_deg = step_deg, align_step_deg, max_lag_deg
        self.cmd = None        # last command, 6 values
        self.aligned = False
        self.stale = False
        self.err = 0.0         # max arm-joint distance between the command and the leader, deg

    @property
    def state(self):
        return "stale (holding)" if self.stale else "following" if self.aligned else "aligning"

    def engage(self, cmd):
        """Start from the follower's current command (6 values)."""
        self.cmd = np.array(cmd, float)
        self.aligned, self.stale = False, False

    def update(self, q_meas, leader_q, leader_age_s):
        """Next command, given the measured arm joints (5, deg; 6 without gripper) and the
        newest leader frame (or, without gripper, the goal it maps to)."""
        self.stale = leader_q is None or leader_age_s > STALE_S
        if self.stale:
            return self.cmd.copy()
        goal = np.clip(np.asarray(leader_q, float), self.lower, self.upper)
        delta = goal - self.cmd
        step = np.full(len(JOINTS), self.step_deg if self.aligned else self.align_step_deg)
        if self.gripper:
            step[-1] = GRIP_STEP
        if np.max(np.abs(self.cmd[self.arm] - q_meas)) > self.max_lag_deg:
            step[self.arm] = 0.0  # let the arm catch up first
        self.cmd = self.cmd + np.clip(delta, -step, step)
        self.err = float(np.max(np.abs(goal[self.arm] - self.cmd[self.arm])))
        if not self.aligned and self.err <= ALIGN_TOL_DEG:
            self.aligned = True
        return self.cmd.copy()


def _self_test():
    lower, upper = np.full(5, -100.0), np.full(5, 100.0)
    f = TeleopFollower(lower, upper, step_deg=4.0, align_step_deg=1.0, max_lag_deg=10.0)
    f.engage([0, 0, 0, 0, 0, 0])

    # far from the leader: slow alignment (1 deg/tick), the gripper at its own rate
    leader = [20, -20, 0, 0, 0, 50]
    cmd = f.update(np.zeros(5), leader, 0.0)
    assert np.allclose(cmd, [1, -1, 0, 0, 0, GRIP_STEP]) and f.state == "aligning", cmd
    for _ in range(30):
        cmd = f.update(cmd[:-1], leader, 0.0)  # the arm keeps up exactly
    assert f.aligned and np.allclose(cmd, leader), cmd

    # aligned: faster, and limited to the joint range
    leader = [200, -20, 0, 0, 0, 50]
    cmd = f.update(cmd[:-1], leader, 0.0)
    assert np.isclose(cmd[0], 24) and f.state == "following", cmd
    for _ in range(40):
        cmd = f.update(cmd[:-1], leader, 0.0)
    assert np.isclose(cmd[0], 100), cmd

    # the arm lags: the arm joints wait, the gripper still moves
    held = f.update(cmd[:-1] - 20, [0, -20, 0, 0, 0, 0], 0.0)
    assert np.allclose(held[:-1], cmd[:-1]) and np.isclose(held[-1], 50 - GRIP_STEP), held

    # stale frame or none: hold the last command
    assert np.allclose(f.update(held[:-1], [0] * 6, STALE_S + 0.1), held) and f.stale
    assert np.allclose(f.update(held[:-1], None, 0.0), held) and f.state == "stale (holding)"

    # re-engaging aligns slowly again
    f.engage(held)
    cmd = f.update(held[:-1], [0, -20, 0, 0, 0, 45], 0.0)
    assert np.isclose(cmd[0], 99) and f.state == "aligning", cmd

    # without gripper (rod arm): joint 6 is an arm joint -- its limits, rate and lag check
    r = TeleopFollower(np.full(6, -85.0), np.full(6, 85.0), step_deg=4.0, align_step_deg=1.0,
                       max_lag_deg=10.0, gripper=False)
    r.engage(np.zeros(6))
    cmd = r.update(np.zeros(6), [0, 0, 0, 0, 0, 120], 0.0)
    assert np.allclose(cmd, [0, 0, 0, 0, 0, 1]) and r.state == "aligning", cmd
    held = r.update(np.array([0, 0, 0, 0, 0, -15.0]), [0, 0, 0, 0, 0, 120], 0.0)  # joint 6 lags
    assert np.allclose(held, cmd), held
    for _ in range(100):
        cmd = r.update(cmd, [0, 0, 0, 0, 0, 120], 0.0)
    assert np.isclose(cmd[5], 85) and r.aligned, cmd

    # the streamer sends at its rate, and survives read errors
    class FakeLeader:
        n = 0

        def read(self):
            self.n += 1
            if self.n == 3:
                raise ConnectionError("bus read failed")
            return [float(self.n)] * 6

    class FakeLink:
        sent = []

        def send_leader(self, q):
            self.sent.append(q)

    link = FakeLink()
    s = LeaderStreamer(FakeLeader(), link, hz=50)
    time.sleep(0.5)
    s.close()
    assert 18 <= len(link.sent) <= 27 and [3.0] * 6 not in link.sent, len(link.sent)
    print("teleop self-test passed")


if __name__ == "__main__":
    _self_test()
