# Rod end effector: hardware reference (gripper → servo A + straight rod)

The SO-101 follower's gripper was removed (2026-10-29 – 11-02). The old gripper servo (**A** below) is remounted as a 6th active joint, and the end effector is a straight cylindrical rod whose flat top face makes flush contact with (inclined) walls. This file records the geometry, the conventions and the servo calibration of that arm. How to calibrate and run it: [ROD_ARM_GUIDE.md](ROD_ARM_GUIDE.md).

> ⚠️ **The old scripts must not be run on the modified arm**: every script in `legacy/` (`visual_servo`, `tag_servo`, `test_ik_real`, `collect_calibration_data`, ...) and `python -m real.teleop` run on its own. They still use the old URDF and drive servo 6 as a 0–100 gripper, so A would swing around. Port them to the new model first. Already on the rod arm: `rod_servo` (the VS), `hover_test`, `joint_sliders`, `save_home_pose`, `collect_tag_calibration`.

---

## 1. Structure and conventions

| Name | Servo | Notes |
|---|---|---|
| **B** | wrist_roll, id 5 | mounting **unchanged** |
| **A** | old gripper servo, id 6 | housing fixed on B's output; now an active joint, `rod_tilt` in the URDF |

**Geometry**
- A's axis is **perpendicular to and intersects** B's axis, at a point on B's axis extended outward (away from the base).
- **D = 120 mm**: from the wrist_flex axis to A's axis, along B's axis (in the model B's axis passes exactly through the wrist_flex axis).
- Rod **diameter 10 mm**. **L = 75 mm**: from A's axis to the rod's top face.
- At A = 0 the rod is collinear with B's axis ("straight").
- Tip frame `rod_tip_link`: origin at the center of the rod's top face, **+Z outward along the rod** (= −wall normal at contact), the same convention as `legacy/apriltag_grid.py`'s "tool +Z points into the surface".

**Zero definitions**
- **A = 0**: rod collinear with B's axis.
- **B = 0**: A's axis parallel to wrist_flex's axis; A and wrist_flex then swing the rod in the same plane.

**Positive directions (measured)**: at B = 0, bending wrist_flex and A the same way by hand raised both readings (wrist_flex 2203→2668, A 1433→2199), so **A's positive direction matches wrist_flex's**. B keeps the original URDF's direction.

**Limits**

| | Mechanical hard stop | Software (URDF) limit | Servo register limit |
|---|---|---|---|
| A | +86.6° / −86.7° (measured) | ±85° | ±85° (1080..3014) |
| B | none (turns freely) | **[−95°, +5°]** | ±95° (966..3128) |

B only uses one side because (B, A) and (B±180°, −A) give the same rod direction; keeping one side removes that mirror solution. The register limits are symmetric because lerobot's degree mode takes the **midpoint** of the limit range as 0°; asymmetric limits would shift the zero.

**Unusual base mounting**: the real arm hangs down, and the URDF's base +z points down in the world (as if mounted inverted). **Don't infer joint directions from real-world left/right/up/down; compare joints against each other.**

**Why 6 DOF**: the old 5-DOF gripper arm could only tilt the tool within the arm's vertical plane, so it couldn't face sideways-inclined walls. Flush flat-face contact is a 5D task (3 position + 2 normal), so the 6 joints leave 1 redundant DOF.
- **Singularity**: A = 0 and B = 0, i.e. the zero pose itself. Numerically, the 5th singular value of the 5D task Jacobian is 0 there; at B = −90°, A = 0 it is 0.012 (not singular).
- So **IK keeps B near −90°**. A's axis is then perpendicular to wrist_flex's: wrist_flex handles pitch, A handles sideways tilt, and the wrist only locks at A = ±90°, which is outside the limits.

Fixed contact point (0.30, 0, 0.10), wall tilted in various directions (IK approach error):

| Wall tilt (yaw / pitch) | Rod arm | B | A | Old gripper arm |
|---|---|---|---|---|
| 0 / 0 | 0.00° | −90 | 0 | 0.1° |
| ±30 / 0 | 0.00° | −90 | ±35 | 28° |
| 45 / 0 | 0.00° | −90 | 52 | 43° |
| −40 / 20 | 0.00° | −90 | −43 | — |
| 25 / −25 | 16° | −95 | 30 | 28° |

The last row misses because wrist_flex hits its −95° limit; that pose is out of reach.

---

## 2. Servo calibration (written to the servos)

Zero pose recorded in [calibration/ab_zero.json](calibration/ab_zero.json). The write tool, [tools/write_wrist_ab_calibration.py](tools/write_wrist_ab_calibration.py), only prints the plan by default; `--write` writes and reads back to verify.

| Servo | Encoder value at zero | Old Homing_Offset | **New Homing_Offset** | **New limits** |
|---|---|---|---|---|
| B (id 5) | 1673 | 1705 | **−374** | 966..3128 |
| A (id 6) | 3853 | −1725 | **1806** | 1080..3014 |

- Conversion: Feetech's `Present_Position = Actual − Homing_Offset` (mod 4096). New offset = encoder value at zero − 2047, so the servo reads 2047 at the zero pose, which is 0° in lerobot's degree mode.
- **Don't rerun the full lerobot calibrate**: joints 1–4 would no longer match the URDF. Re-zero a single servo instead. Besides 5 and 6 above, servo 1 (shoulder_pan) was re-zeroed on 2026-11-15 after its link was replaced: Homing_Offset −771 → −762.
- With A at +73° the encoder has passed the 0/4095 wrap and A still holds position normally: the servo controls in the offset coordinates.

**⚠️ Calibration file gotcha**: lerobot actually loads
`~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`;
the copy in [calibration/lerobot/](calibration/lerobot/) is only a backup. Keep the two identical, or a default `connect()` prompts you to press Enter and then **writes the stale values back to the servos**. The write tool updates both.

**Cable wind-up**: a joint driven a long way (an early slider script clamped an out-of-range B to +5° and turned it there) twists the cable crossing B's rotation (B→A). The encoder only knows the absolute position within one turn, so **software cannot see how many turns the cable is twisted**; fix it physically: park B at −45°, unplug that cable without turning the servo, let it untwist, plug it back in.

---

## 3. Code

- **URDF** [models/so101_rod.urdf](models/so101_rod.urdf). The original `so101_new_calib.urdf` is kept unchanged for the old scripts. Relative to it: `wrist_roll`'s old gripper zero offset `0.0487` set to 0, limits [−95°, +5°]; the jaws, the `gripper` joint and `gripper_frame_link` removed; servo A uses the STS3215 mesh at its new place, the bracket is a placeholder box; new joint `rod_tilt` at (0, 0, −0.0589) (= 120 − 61.1 mm), `axis="0 1 0"`, ±85°; `rod_link` (Ø10 × 75 mm) and `rod_tip_link` at (0, 0, −0.075), rpy (0, π, 0). Masses are estimates (A + bracket 65 g, rod 10 g); they only affect simulation.
- **IK** [so101/ik.py](so101/ik.py): `ROD_URDF`, `ROD_TIP_LINK`, `ROD_Q_REST` (B = −90°). `ik_approach(..., q_rest=, rest_gain=)` pulls the joints toward `q_rest` in the null space of the position and approach-direction tasks. The solution families meet only at the singularity, which that pull cannot cross, so each seed is also tried with its rest joints set to the rest values, and among the solutions within 0.5° of the approach the one nearest rest wins. `python -m so101.ik --rod` is the self-test.
- **Driver** [real/rod_follower.py](real/rod_follower.py): `SO101RodFollower` reads and commands servo 6 in **degrees**; the motor keeps its name `gripper`, so the calibration file and the leader stay unchanged. `read_q` / `action` convert between URDF joint names (radians) and motor names (degrees). lerobot's 50 % torque cap on servo 6 is kept (~17 N of push at L = 75 mm).
- **Shared code** [real/rod_common.py](real/rod_common.py): `Calibration` loads `tag_robot_calibration.json` (`to_base` for tag points, × k; `to_cam_metric` for depth points, no k; `chain()` applies D, L and the zero offsets and narrows the limits so readings stay inside the URDF's); `plan_contact` (IK at the contact pose, a straight line out along the normal, a wall-safe transit); `make_robot` / `start_robot`.
- **Joint sliders** [real/joint_sliders.py](real/joint_sliders.py): 6 sliders and a 3D stick figure (blue the target, orange the real arm). Each joint moves at most `--step-deg` per tick; joints outside the URDF limits at startup make it exit before the torque goes on. `--sim` drives only the screen.
- **Home pose** [real/save_home_pose.py](real/save_home_pose.py): stores servo 6 in degrees and marks the file `"arm": "rod"`; rod_servo refuses an unmarked (gripper-arm) home. `calibration/home_pose.json` is tracked in git (the arm's home on its current mount); re-save it after remounting the arm.

**Calibration model** ([real/calibrate_tag_robot.py](real/calibrate_tag_robot.py)): the rod's face is pressed flat on board circles at known positions, so each contact constrains position (3D) and normal (2D). The circle in the camera frame is c = k(R_n·x + t_n), in the base frame R·c + t; it must equal the FK rod-face center, with the rod's axis along the board's inward normal. Unknowns: camera→base R, t; tag scale k; dD, dL; B and A zero offsets; the `arm` group (shoulder_lift, elbow_flex, wrist_flex zero offsets; shoulder_pan's is absorbed by the camera). Levenberg-Marquardt in numpy. The offsets are applied in software (model = reading + offset), never written to the servos or the URDF.

---

## 4. Open

1. **Clamp B's commands**: hardware allows +95° but the working range ends at +5°. rod_servo (teleop included) and hover_test only command inside the URDF limits (the chain's narrowed limits). `move_to_home` ([real/home_pose.py](real/home_pose.py)) does not: it steps straight to the saved home. Clamp B to [−95°, +5°] in the driver too.
2. **MuJoCo model**: the MuJoCo scenes (`legacy/models/`, `so101_new_calib.xml` and friends) still have the gripper; make rod-arm versions.

---

## Appendix: other Q&A

- **Where is the DH table?** There isn't one in the repo. Kinematics come straight from each URDF `<joint>`'s `<origin xyz rpy>` and `<axis>`; `so101/ik.py` parses the URDF and chains them for FK. To change link lengths or the end effector, edit the URDF origins.
- **How to build a URDF without full CAD?** IK only needs each joint axis's position, direction and zero; shapes only matter for display and simulation. Keep the original CAD numbers for unchanged parts, measure the changed parts with calipers (preferably as changes relative to the original design), then fit away the remaining error with calibration data.
