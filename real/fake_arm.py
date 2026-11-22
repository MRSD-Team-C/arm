"""A stand-in for the rod arm (rod_servo --arm fake): no motor bus, the joints simply are
what was last commanded. For running rod_servo's vision without the arm attached -- e.g.
recording the drone hover (real.wall_hover --dry-run) with only the camera on the drone,
or the simulation. Starts at the given pose (the saved home), so the arm's view of the
world (calibration: camera -> base) is the one it would have at home.

Implements only what rod_servo and real.home_pose use: get_observation, send_action,
config.max_relative_target / disable_torque_on_disconnect, disconnect.
"""

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class _Config:
    max_relative_target = None
    disable_torque_on_disconnect = False


class FakeRodArm:
    def __init__(self, start=None):
        self.config = _Config()
        self._q = {f"{m}.pos": 0.0 for m in MOTORS}
        if start:
            self._q.update({k: float(v) for k, v in start.items() if k.endswith(".pos")})

    def get_observation(self):
        return dict(self._q)

    def send_action(self, action):
        for k, v in action.items():
            if k.endswith(".pos"):
                self._q[k] = float(v)
        return action

    def disconnect(self):
        pass
