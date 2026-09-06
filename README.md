# SO-101 IK + MuJoCo Simulation

Inverse kinematics and a live web-based control panel for the SO-101 robot arm,
simulated in MuJoCo. Includes a second, ceiling-mounted ("inverted") scene
variant with fake test walls for probing contact forces around the arm.

## Contents

- `ik_so101.py` -- Standalone inverse kinematics solver. Parses `so101_new_calib.urdf`
  to build a forward-kinematics chain and geometric Jacobian, then solves
  position/pose targets with damped least-squares (with random restarts and
  joint-limit clamping). No ROS/PyBullet dependency, just `numpy`.
  Run `python ik_so101.py` for a self-test, or `python ik_so101.py x y z` to
  solve a single target.
- `mujoco_ik_demo.py` -- CLI demo that solves IK for a target position and drives
  the MuJoCo model to it, with an optional live viewer (`--scene table|inverted`).
- `web_ik_control.py` -- Live web control panel: X/Y/Z + roll/pitch/yaw sliders
  drive IK in real time against a running MuJoCo viewer, plus live servo-load
  and wall-contact-force readouts (see below). Requires `mujoco` and `flask`.

### Robot description files

- `so101_new_calib.urdf` / `so101_new_calib.xml` -- URDF and MJCF for the
  SO-101, table-mounted (base sitting at the world origin). Generated via
  [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot); joint zero
  is calibrated to the middle of each joint's range.
- `so101_inverted.xml` -- Same robot, remounted overhead (base at
  `pos="0 0 0.5" quat="0 1 0 0"`, i.e. flipped 180 deg about X) so the arm
  hangs down instead of sitting on a table.
- `joints_properties.xml` -- Shared motor/joint parameter defaults (STS3215
  servos), included by the MJCF files.
- `scene.xml` -- Full MuJoCo scene: table-mounted arm, floor, and 5 fake test
  walls (front/left/right/above/below) sized to sit within the arm's sampled
  reachable workspace.
- `scene_inverted.xml` -- Full MuJoCo scene: overhead-mounted arm (via
  `so101_inverted.xml`), a visual mount bracket, and the same 5 fake walls
  repositioned for this scene's (different) reachable workspace.
- `assets/` -- STL meshes referenced by the URDF/MJCF files above.

## Running the web control panel

```
pip install mujoco flask numpy
python web_ik_control.py                    # table-mounted arm
python web_ik_control.py --scene inverted   # ceiling-mounted, hanging arm
```

Then open `http://127.0.0.1:5000`. A MuJoCo viewer window opens separately.

- X/Y/Z/orientation sliders solve IK (base frame) and drive the arm live.
- A toggle restricts `shoulder_pan`'s range to a chosen min/max in degrees.
- The inverted scene starts folded into a compact, collision-free rest pose
  instead of the extended default (found by minimizing reach from the base
  while rejecting any self-colliding configuration).
- "Servo load" bars show each actuator's live torque as a % of its max
  (`data.actuator_force` vs. `forcerange`).
- "Wall contact force" bars show live contact force (N) between the arm and
  each of the 5 fake walls (`mj_contactForce`), for testing how the arm
  applies force at different points in its workspace.

## Notes

- The SO-101 has 5 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`,
  `wrist_flex`, `wrist_roll`), so it's kinematically redundant for a 3-DOF
  position target and generally cannot hit an arbitrary 6-DOF pose -- the
  IK solver's `mode="pose"` tracks orientation only in a least-squares sense.
- The gripper jaw joint is independent of the IK chain and driven directly.
