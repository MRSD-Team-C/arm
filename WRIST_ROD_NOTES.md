# End-effector redesign: gripper → servo A + straight rod (2026-10-29 – 11-02)

The SO-101 follower's gripper was removed. The old gripper servo (**A** below) is remounted as a 6th active joint, and the end effector is now a straight cylindrical rod whose flat top face makes flush contact with (inclined) walls. This file records the conventions agreed on, the measurements, the code changes, the verification results and the work still open.

> ⚠️ **The old scripts must not be run on the modified arm**: `teleop`, `tag_servo`, `visual_servo`, `home_pose`, `test_ik_real`, `test_path_planning_real`, `collect_calibration_data`, etc. They still use the old URDF and drive servo 6 as a 0–100 gripper, so A would swing around. Port them to the new model first.

---

## 1. Structure and conventions

| Name | Servo | Notes |
|---|---|---|
| **B** | wrist_roll, id 5 | mounting **unchanged** |
| **A** | old gripper servo, id 6 | housing fixed on B's output; now an active joint, `rod_tilt` in the URDF |

**Geometry**
- A's axis is **perpendicular to and intersects** B's axis, at a point on B's axis extended outward (away from the base).
- **D = 120 mm**: from the wrist_flex axis to A's axis, along B's axis (in the model B's axis passes exactly through the wrist_flex axis).
- Rod **diameter 10 mm**. **L = 42 mm**: from A's axis to the rod's top face.
- At A = 0 the rod is collinear with B's axis ("straight").
- Tip frame `rod_tip_link`: origin at the center of the rod's top face, **+Z outward along the rod** (= −wall normal at contact), the same convention as `apriltag_grid.py`'s "tool +Z points into the surface".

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

---

## 2. Servo calibration (written to the servos)

Zero pose recorded in [calibration/ab_zero.json](calibration/ab_zero.json). The write tool, [tools/write_wrist_ab_calibration.py](tools/write_wrist_ab_calibration.py), only prints the plan by default; `--write` writes and reads back to verify.

| Servo | Encoder value at zero | Old Homing_Offset | **New Homing_Offset** | **New limits** |
|---|---|---|---|---|
| B (id 5) | 1673 | 1705 | **−374** | 966..3128 |
| A (id 6) | 3853 | −1725 | **1806** | 1080..3014 |

- Conversion: Feetech's `Present_Position = Actual − Homing_Offset` (mod 4096). New offset = encoder value at zero − 2047, so the servo reads 2047 at the zero pose, which is 0° in lerobot's degree mode.
- **Only servos 5 and 6 were changed.** Joints 1–4 must not be touched, and **don't rerun the full lerobot calibrate**, or they will no longer match the URDF.
- Check: with A at +73° the encoder has passed the 0/4095 wrap and A still holds position normally. So the servo controls in the offset coordinates and the zero scheme is sound.

**⚠️ Calibration file gotcha**: lerobot actually loads
`~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`;
the copy in [calibration/lerobot/](calibration/lerobot/) is only a backup. Keep the two identical, or a default `connect()` prompts you to press Enter and then **writes the stale values back to the servos**. The write tool now updates both.

---

## 3. Code changes

### New URDF: [models/so101_rod.urdf](models/so101_rod.urdf)
The original `so101_new_calib.urdf` is kept unchanged for the old scripts. Changes relative to it:
- `wrist_roll`: the old gripper's zero offset `0.0487` in its rpy set to 0; limits [−95°, +5°].
- `gripper_link`: fixed jaw removed; servo A uses the STS3215 mesh at its new place, with the midpoint of its axis on B's axis; the bracket is a placeholder box.
- New joint `rod_tilt`: origin (0, 0, −0.0589) (= 120 − 61.1 mm), `axis="0 1 0"`, limits ±85°.
- New `rod_link` (Ø10 × 42 mm cylinder) and `rod_tip_link` (at (0, 0, −0.042), rpy (0, π, 0)).
- Removed: the moving jaw, the `gripper` joint and `gripper_frame_link`.
- Masses are estimates (A + bracket 65 g, rod 10 g); they only affect simulation.

**Forward-kinematics checks**: A and B axes perpendicular and intersecting (line distance 0.000 mm); D = 120.0 mm, L = 42.0 mm; at B = 0 A's axis ∥ wrist_flex's, at B = −90° perpendicular; the first 5 joints' origins and axes identical to the old URDF.

### IK: [so101/ik.py](so101/ik.py)
- New constants `ROD_URDF`, `ROD_TIP_LINK`, `ROD_Q_REST` (B = −90°).
- `ik_approach(..., q_rest=, rest_gain=)`: pulls the joints toward `q_rest` in the null space of the position and approach-direction tasks.
- The solution families meet only at the singularity, which the null-space pull cannot cross. So with `q_rest` each seed is also tried with its rest joints set to the rest values, and among the solutions within 0.5° of the approach the one nearest rest wins.
- `python -m so101.ik --rod` runs the new chain's self-test.

**Test results**
- New-chain self-test: 200/200 converged; approach self-test worst error 0.4°. The old chain's results are unchanged from before the edit (its one 199/200 non-convergence was already there).
- 40 random reachable contact poses: all converged, median B = −90°.
- Fixed contact point (0.30, 0, 0.10), wall tilted in various directions:

| Wall tilt (yaw / pitch) | New chain approach error | B | A | Old gripper arm error |
|---|---|---|---|---|
| 0 / 0 | 0.00° | −90 | 0 | 0.1° |
| ±30 / 0 | 0.00° | −90 | ±35 | 28° |
| 45 / 0 | 0.00° | −90 | 52 | 43° |
| −40 / 20 | 0.00° | −90 | −43 | — |
| 25 / −25 | 16° | −95 | 30 | 28° |

  The last row misses because wrist_flex hits its −95° limit; that pose is out of reach.
- Cost: about 340 ms per solve, slower than before; may need optimizing on the Jetson.

### Driver: [real/rod_follower.py](real/rod_follower.py)
- `SO101RodFollower`: reads and commands servo 6 in **degrees**. The motor keeps its name `gripper`, so the calibration file and the leader stay unchanged.
- `read_q(robot, joints)` / `action(joints, q)`: convert between URDF joint names (e.g. `rod_tilt`, radians) and motor names (degrees).
- lerobot's 50% torque cap on servo 6 is kept (at L = 42 mm, roughly 30+ N of push).

### Joint-slider test: [real/joint_sliders.py](real/joint_sliders.py)
- tkinter: 6 sliders and a 3D stick-figure arm. Blue is the slider target, orange the measured real arm, the red stub the rod direction. Drag to rotate, scroll to zoom; "Flip" draws the arm as mounted (hanging).
- Each joint moves at most `--step-deg` per tick (default 1°, ~30 Hz); a joint lagging its command by more than 8° stops advancing; lerobot's `max_relative_target` is a further cap.
- **Limits are checked at startup, before the torque is turned on**: if any joint is outside the URDF limits the script exits and asks you to turn it back by hand, instead of driving it there.
- Closing the window leaves the torque on so the arm holds its pose; `--release-on-exit` lets it go limp. `--sim` drives only the screen.

### Cable wind-up incident (resolved)
The slider script's first version found B outside the URDF limits at startup, clamped it to +5° and drove it there, turning it a long way and winding up the cable.
- Diagnosis: registers, zeros and limits were all correct; B's hardware limits are ±95°, so the servo cannot turn more than one revolution in one move.
- The cause was the script's startup logic, now replaced by the limit check above.
- Fix applied: B parked at **−45°** (middle of its working range) and, **without turning the servo**, the cable crossing B's rotation (B→A) was unplugged, allowed to untwist, and plugged back in neatly. The encoder only knows the absolute position within one turn; **software cannot see how many turns the cable is twisted**, so this can only be fixed physically.

---

## 4. Camera calibration (new method; tools ready, waiting for data)

**Why recalibrate**: the old method (red circle + Kabsch) computed every tip point for the old gripper tip, so the new end effector requires a fresh calibration. Extra joints and the singularity don't affect calibration itself, which only uses FK. The old residual was ~8 mm.

**New method**: targets are circles at known positions on the tag board. The rod is pushed by hand and its face pressed flat on a circle, so each contact constrains both position (3D) and normal (2D). All parameters are fit together.

### Board: [tools/make_tag_board.py](tools/make_tag_board.py) → [calibration/tag_board.pdf](calibration/tag_board.pdf) / [.json](calibration/tag_board.json)
- A4 landscape. tag36h11, **40 mm** black squares; id 0 is the reference tag (left), id 1 on the right; inner edges 90 mm apart, **centers 130 mm apart**.
- Circles **20 mm** across, centered on the points of a **60 mm grid**, skipping those overlapping a tag or its white quiet zone: 13 circles. Each has a 10 mm inner ring (the rod's face) and a crosshair. A 100 mm scale bar is at the bottom.
- Frame follows `apriltag_grid`: origin at the reference tag's center, +X toward the aux tag, +Y up the page, +Z out of the paper.
- Check: detecting the rasterized PDF as a fake camera image gives 39.88 mm tag sides and 130.05 mm center distance; projected circle centers are within 0.37 mm of the printed ones.
- Note: the old board had tags but no circles; use this print instead. `calibration/tag_pair.json` was learned with the old tag size and is stale; run `apriltag_grid` with `--relearn` next time.

### Collection: [real/collect_tag_calibration.py](real/collect_tag_calibration.py)
- At startup it waits for you to hold the arm and press Enter, then **turns the torque off**. Click the circle you'll touch, press the rod's face flat onto it covering the inner ring, hold still and press SPACE. 10 frames are captured; the capture is rejected if the arm or board moved.
- Each capture records: the 6 joint angles; the board pose (PnP on the corners of every visible tag at their printed positions); D435 depth at each tag's center.
- Plan: 2–3 wrist poses per circle (A on both sides); 3–4 board poses (flat, tilted ~30° two ways, near and far); about 40 captures in total.
- Appended to `calibration/tag_calibration_points.json`. `--fresh` starts over (old file kept as .bak). `u` undoes, `q` saves and quits.

### Fit: [real/calibrate_tag_robot.py](real/calibrate_tag_robot.py)
- Model: the circle in the camera frame is c = k(R_n·x + t_n), in the base frame R·c + t. It must equal the FK rod-face center, with the rod's axis along the board's inward normal.
- 11 unknowns: camera→base R, t; tag scale k; dD, dL; B and A zero offsets. Levenberg-Marquardt in numpy (no scipy in the environment).
- Output: per-capture error and leave-one-out (LOO) error; parameters with standard deviations; an independent check of k against D435 depth; the B/A zero offsets converted into Homing_Offset tick changes.
- Saved to `calibration/tag_robot_calibration.json`. It does **not** overwrite the old `camera_robot_calibration.json` and does **not** modify the URDF.
- Options: `--fix kin|len|zero|scale|cam` holds parameter groups fixed, `--exclude` drops bad captures, `--angle-weight` sets the angle weight (default 0.05 m/rad).
- Synthetic-data check (36 captures with known errors and noise):

| | True | Fit |
|---|---|---|
| k | 1.012 | 1.0126 ± 0.0011 |
| D | 122.5 mm | 122.4 ± 0.2 |
| L | 40.5 mm | 40.8 ± 0.3 |
| B zero | +1.20° | +1.31 ± 0.17 |
| A zero | −0.80° | −0.69 ± 0.11 |

  Residual 1.3 mm, matching the injected noise. With the kinematic parameters fixed and only the camera fit, the residual rises to 1.7 mm and k picks up a bias.

---

## 5. Commands

```bash
conda activate lerobot
python -m so101.ik --rod                               # rod-chain IK self-test
python -m real.joint_sliders [--sim] [--step-deg 0.5]  # sliders driving the real arm or sim
python -m tools.write_wrist_ab_calibration [--write]   # A/B zeros and limits (prints only by default)
python -m tools.make_tag_board                         # regenerate the board
python -m real.collect_tag_calibration [--fresh]       # collect calibration contacts (turns torque off)
python -m real.calibrate_tag_robot [--fix kin] [--exclude N ...]
```

---

## 6. To do

1. **Camera calibration**: print the board at 100% and measure it, glue it to something rigid; make sure the camera is in its final mounting; collect ~40 captures; fit; then decide whether to update the URDF's D, L and the A/B zeros.
2. **Port the old scripts** to `so101_rod.urdf` + `SO101RodFollower` + `ik_approach(q_rest=ROD_Q_REST)`: tag_servo, teleop, visual_servo, home_pose, test_ik_real, test_path_planning_real, collect_calibration_data, print/save_home_pose, path_planning. Re-save `calibration/home_pose.json` too.
3. **Teleop mapping**: leader gripper handle → A (`remote_link`, `teleop`, `ground_station`).
4. **Clamp B's commands**: hardware allows +95° but the working range ends at +5°. Clamp B to [−95°, +5°] in the driver so the cable can't twist from its −45° neutral to +140°.
5. **MuJoCo model**: update `so101_new_calib.xml` and friends for the new end effector.
6. **IK speed**: ~340 ms per solve may need optimizing for tag_servo on the Jetson.
7. **Commit**: none of this is committed or pushed yet. Suggested three commits: new end-effector model and driver, slider tool, tag-board calibration.

---

## Appendix: other Q&A

- **Where is the DH table?** There isn't one in the repo. Kinematics come straight from each URDF `<joint>`'s `<origin xyz rpy>` and `<axis>`; `so101/ik.py` parses the URDF and chains them for FK. To change link lengths or the end effector, edit the URDF origins.
- **How to build a URDF without full CAD?** IK only needs each joint axis's position, direction and zero; shapes only matter for display and simulation. Keep the original CAD numbers for unchanged parts, measure the changed parts with calipers (preferably as changes relative to the original design), then fit away the remaining error with calibration data.
