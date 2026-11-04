# End-effector redesign: gripper → servo A + straight rod (2026-10-29 – 11-02)

The SO-101 follower's gripper was removed. The old gripper servo (**A** below) is remounted as a 6th active joint, and the end effector is now a straight cylindrical rod whose flat top face makes flush contact with (inclined) walls. This file records the conventions agreed on, the measurements, the code changes, the verification results and the work still open.

> ⚠️ **The old scripts must not be run on the modified arm**: `teleop`, `tag_servo`, `visual_servo`, `test_ik_real`, `test_path_planning_real`, `collect_calibration_data`, etc. They still use the old URDF and drive servo 6 as a 0–100 gripper, so A would swing around. Port them to the new model first. Already on the rod arm: `rod_servo` (the VS), `hover_test`, `joint_sliders`, `save_home_pose`, `collect_tag_calibration`.

---

## 1. Structure and conventions

| Name | Servo | Notes |
|---|---|---|
| **B** | wrist_roll, id 5 | mounting **unchanged** |
| **A** | old gripper servo, id 6 | housing fixed on B's output; now an active joint, `rod_tilt` in the URDF |

**Geometry**
- A's axis is **perpendicular to and intersects** B's axis, at a point on B's axis extended outward (away from the base).
- **D = 120 mm**: from the wrist_flex axis to A's axis, along B's axis (in the model B's axis passes exactly through the wrist_flex axis).
- Rod **diameter 10 mm**. **L = 75 mm**: from A's axis to the rod's top face (42 mm until the rod was lengthened by 33 mm, 2026-11-03).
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
- 2026-11-02: on this machine the cache still held the old ids 5/6 values (dated 09-21). It was overwritten with the backup; the old file is kept beside it as `my_awesome_follower_arm.json.bak-20261102-154056`. A read-only check the same day found all 6 servos' Homing_Offset and limits equal to the file.

---

## 3. Code changes

### New URDF: [models/so101_rod.urdf](models/so101_rod.urdf)
The original `so101_new_calib.urdf` is kept unchanged for the old scripts. Changes relative to it:
- `wrist_roll`: the old gripper's zero offset `0.0487` in its rpy set to 0; limits [−95°, +5°].
- `gripper_link`: fixed jaw removed; servo A uses the STS3215 mesh at its new place, with the midpoint of its axis on B's axis; the bracket is a placeholder box.
- New joint `rod_tilt`: origin (0, 0, −0.0589) (= 120 − 61.1 mm), `axis="0 1 0"`, limits ±85°.
- New `rod_link` (Ø10 × 75 mm cylinder) and `rod_tip_link` (at (0, 0, −0.075), rpy (0, π, 0)).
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
- lerobot's 50% torque cap on servo 6 is kept (at L = 42 mm, roughly 30+ N of push; ~17 N at L = 75 mm).

### Joint-slider test: [real/joint_sliders.py](real/joint_sliders.py)
- tkinter: 6 sliders and a 3D stick-figure arm. Blue is the slider target, orange the measured real arm, the red stub the rod direction. Drag to rotate, scroll to zoom; "Flip" draws the arm as mounted (hanging).
- Each joint moves at most `--step-deg` per tick (default 1°, ~30 Hz); a joint lagging its command by more than 8° stops advancing; lerobot's `max_relative_target` is a further cap.
- **Limits are checked at startup, before the torque is turned on**: if any joint is outside the URDF limits the script exits and asks you to turn it back by hand, instead of driving it there.
- Closing the window leaves the torque on so the arm holds its pose; `--release-on-exit` lets it go limp. `--sim` drives only the screen.

### Hover test: [real/hover_test.py](real/hover_test.py)
The first script that moves the rod arm from the camera, used to judge the calibration before porting tag_servo.
- Click a circle and it plans a path, drawn in yellow. The board pose is frozen at the click: the mean of the last second, two-tag frames preferred.
- `g` moves: a wall-safe transit (`wall_collision`, board plane as the wall) to 60 mm out along the normal, then straight in to 20 mm above the circle, rod axis on the normal.
- `[` / `]` step the height through 2–40 mm, `r` backs out, `x` stops, `q` backs out and quits (torque stays on).
- The model's rod is drawn green on the video; its offset from the real rod is the calibration error. On settling, the terminal prints the model tip vs the circle and command − measured per joint (sag).
- Applies `tag_robot_calibration.json` fully: k, D, L, and the zero offsets in software. IK runs on model angles, with limits narrowed so the readings stay inside the URDF's. It refuses targets the rod can't face within `--max-angle-deg` (3°).
- Startup is like joint_sliders: limit check before torque, then Goal = Present before torque on, then VS's heavy-joint PID (a brief limp while it is written).
- `--sim` reads the arm once and drives only the screen.
- No start limit check (removed at the user's request, 2026-11-02): a joint outside the URDF limits only prints a note. The arm holds where it is and the first path brings it back. (wrist_flex rests at about −95.7°, just past its limit.)
- Runs leave the torque on; `--release` lets the arm go limp (support it).
- Refusals show as a red ring, a red status line and `REFUSED …` in the terminal.
- Offline tests (scratch): 110 of 143 targets from 11 captured board poses planned. Hover tip on target; axis ≤ 2.3°; hovers ≥ 15 mm clear of the board; readings inside the limits. The main loop ran on a synthetic camera with scripted keys (click, g, [ ], r, retarget, q). Not yet run on the real arm.

### Shared rod-arm code: [real/rod_common.py](real/rod_common.py)
- `Calibration`: loads `tag_robot_calibration.json`. It provides `to_base` (tag points, × k), `to_cam`, `to_cam_metric` (depth points, no k) and `chain()`, which applies D, L and the offsets and narrows the limits so readings stay inside the URDF's.
- `plan_contact`: IK at the contact pose with `q_rest=ROD_Q_REST`, a straight line out along the normal, and a wall-safe transit.
- `make_robot` / `start_robot`: Goal = Present, configure, VS heavy-joint PID.

### Home pose: [real/save_home_pose.py](real/save_home_pose.py)
- Ported to the rod arm: SO101RodFollower; servo 6 stored in degrees as "gripper.pos"; marked `"arm": "rod"`; no torque change.
- The old `home_pose.json` is from the gripper arm (wrist_roll +85°, gripper 0–100); it is kept as `.bak` on the first save. **It must be re-saved before using rod_servo**; rod_servo refuses an unmarked home and then holds instead of homing. `home_pose.json` is per setup and no longer in git (it was already in `.gitignore`): save it on each machine the arm is mounted to.

### Final VS: [real/rod_servo.py](real/rod_servo.py) (2026-11-02)
User's choices: AprilTag board targets, collision wall from depth, continuous following at 5 mm, remote kept but teleop disabled, no start limit check, no "skip unreachable targets".

**Behaviour**
- Target: a click on a board circle, or on any board-plane point (ray ∩ board plane). It is kept in board coordinates and moves with the board. Board pose: PnP of all visible tags at the printed layout, through the calibration, EMA-filtered (tag_servo's PoseFilter). A board facing away from the base is ignored.
- Wall: WallTracker on D435 depth (metric camera → base with R, t; no k), acquired through the board (or the target) and tracked, with the arm's points masked. Body `--clearance` 3 cm; rod face `--tip-clearance` 1 mm (below the 5 mm contact offset, to allow for depth noise). The HUD shows the board-vs-depth-wall offset and angle.
- Sequence (`RodSequencer`, hardware-free):
  - planning in a spawned worker process, then transit (replans on > 1 cm / 3° target motion, or when the wall enters the path);
  - a straight line in to 5 mm, then contact following: a move of > 2 mm / 1° is followed by a straight line from the command; a jump of > 3 cm / 10° backs out along the normal and replans. If the board is hidden near contact the approach finishes onto the last known point.
  - Lost: hold, then after 3 s back out and go home; the target is kept 10 s and resumes if the board returns.
  - Unreachable: retried every 2 s or when it moves while the arm holds; after `--max-tries` (3) failed plans before reaching it, the target is released (home after 3 s) and the ground station shows a red "CAN'T PLAN" banner with the reason for 10 s (status field `alert`; 2026-11-02, was: retried forever, which kept the planner and the wall fit busy and caused a ~4-core CPU peak). Picking it again starts a new count.
  - Release or switch: back out first. While holding, the wall entering the clearance makes the arm back away 6 cm along the wall normal.
- Startup: `move_to_home` (straight joint space, not wall-aware, as the old VS). Esc / SIGTERM: back out, step home, release torque.
- Remote: start / stop / release / reset_wall / select_at as before; grid commands are refused with a reason; status fields compatible with ground_station. Teleop: see to-do 3.

**Tests (offline)**
- `python -m real.rod_servo --self-test`: a simulated arm on the calibrated chain and a board pose from the calibration captures. It goes through slow drift, a 4 cm jump, short and long occlusion (home, resume), a switch, an unreachable target (kept, retried), and release. Result: face error median 0.8 mm, max 2.0 mm (the follow threshold); axis 0.0°; body ≥ 32 mm clear.
- `main()` was also driven with a synthetic colour + depth camera, a fake arm and scripted clicks (scratch test), on a flat and a ~30° tilted board pose: depth wall within 0.6 mm / 0.2° of the tag plane; contact at 5.0 mm, axis 0.0–2.9°.
- Not yet run on the real arm.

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

**The actual print is scaled (2026-11-02)**: measured tag side **37 mm** (design 40), 100 mm bar **94 mm**. `tag_board.json` was rewritten with `python -m tools.make_tag_board --measured-tag-mm 37 --measured-bar-mm 94`: tag_size 37.0 mm, layout ×0.94 (tag centers 122.2 mm apart, circle grid 56.4 mm, circles 18.8 mm). The PDF is unchanged; the design JSON is backed up as `calibration/tag_board.design.json`; the JSON's `print` block records the measurements.
- The two measurements disagreed (tag 0.925 vs bar 0.940). A4 landscape printed "fit to page" on US Letter comes out at exactly **0.9407** (bar 94.1 mm, tag 37.6 mm). `python -m tools.check_tag_board_print` (board face-on at 0.36 m, 90 frames) read the tag side implied by the layout as **37.48 mm**, which is about 37.7 mm after the ~0.25 mm low bias seen in the synthetic test. So the JSON now uses **tag 37.6 mm, bar 94 mm** (uniform ×0.94): `python -m tools.make_tag_board --measured-tag-mm 37.6 --measured-bar-mm 94`. A uniform scale error is absorbed by the fit's k; a tag-vs-layout mismatch is not, so single-tag and two-tag captures would disagree.
- `collect_tag_calibration` now refuses to append to a point file collected with a different `tag_board.json` (use `--fresh`).

**D435 must be on USB 3**: over USB 2.1, `start_camera()` (color 1280×720@30 + depth 848×480@30) fails with "Couldn't resolve requests", so `collect_tag_calibration` won't start; only lower modes exist (color 1280×720 up to 15 fps, depth 848×480 up to 10 fps). On 2026-11-02 it was moved to USB 3.2 and `start_camera()` works.

### Collection: [real/collect_tag_calibration.py](real/collect_tag_calibration.py)
- At startup it waits for you to hold the arm and press Enter, then **turns the torque off**. Click the circle you'll touch, press the rod's face flat onto it covering the inner ring, hold still and press SPACE. 10 frames are captured; the capture is rejected if the arm or board moved.
- Each capture records: the 6 joint angles; the board pose (PnP on the corners of every visible tag at their printed positions); D435 depth at each tag's center.
- Plan: 2–3 wrist poses per circle (A on both sides); 3–4 board poses (flat, tilted ~30° two ways, near and far); about 40 captures in total.
- Appended to `calibration/tag_calibration_points.json`. `--fresh` starts over (old file kept as .bak). `u` undoes, `q` saves and quits.

### First collection (2026-11-02, 48 captures): not usable, but diagnostic
Coverage was fine: all 13 circles, A ±(14 each), B mostly near −90°, ~7 board poses (z 0.18–0.31 m, tilt up to 36°). The fit was bad: 8.8 mm / 6.3° rms, with D = 135.6 and L = 21.5 mm (nonsense). Diagnostic fits (scratch scripts, not in the repo) found two causes:
1. **Joints 2–4 zeros are off by several degrees**, which the 11-parameter model cannot absorb: adding zero offsets for shoulder_lift / elbow_flex / wrist_flex gave about −1.5…−3.6°, −6.7°, −4.8°; rms fell from 10.0 to 6.0 mm; and k moved from 0.934 to 0.991, agreeing with the D435 depth check (0.991). This is probably also why the old method's residual was ~8 mm. `calibrate_tag_robot.py` should get an optional group for these offsets (shoulder_pan's is not identifiable; the camera absorbs it).
2. **The board was not flat or flexed under the rod** (it was paper on a hand-held plastic lid). The residual ran along the rod, by circle position: +3…+8 mm between the tags, −4…−14 mm outside them. Letting each circle have its own height off the tag plane put the outer circles ~10 mm lower than the middle and cut the rms to 4.1 mm (3.0 mm on two-tag captures). PnP depth agreed with D435 depth to 1–2 mm, so the camera side was fine. Two-tag captures were better than single-tag ones (5.1 vs 6.8 mm).

Redo it with the board on a rigid flat plate (glass, acrylic, aluminium), fixed or clamped rather than hand-held, keeping both tags in view where possible.

**Provisional calibration from this data** (to try VS before re-collecting): `python -m real.calibrate_tag_robot --fix len --min-tags 2` → `calibration/tag_robot_calibration.json`. It uses the 27 two-tag captures, holds D and L at the URDF values and frees the camera, k and five zero offsets.
- Result: 4.7 mm rms, LOO 5.4 mm, axis 4.0°; k = 0.992, agreeing with D435 depth (ratio 0.999).
- Zero offsets (model = reading + offset): shoulder_lift −1.2 ± 1.5°, elbow_flex −8.1 ± 0.9°, wrist_flex −5.7 ± 0.8°, wrist_roll −6.1 ± 1.5°, rod_tilt +2.3 ± 0.6°.
- Consumers must apply k (or the effective tag size) **and the offsets in software**. Nothing was written to the servos or the URDF.

### Second collection (2026-11-03, 55 captures, board on a rigid plate)
- Captures #26 and #50 as the capture screen numbers them (1-based; file indices 25, 49) had the wrong circle selected (145 / 55 mm off) and were deleted; the 55-capture file is kept as `tag_calibration_points.json.bak-55`.
- Coverage of the 53 left: all 13 circles, B at −178 / −90 / 0 / +90, A −50…+45°, board 0.22–0.39 m away, tilted 2–42°, 41 two-tag. No per-circle bias, so the board is flat now.
- With L free the fit gave L = 67–72 mm in every split (URDF: 42). **The rod had been lengthened by 33 mm**, so the URDF now has L = 75 mm. Holding D = 120, L = 75 fits as well as L free (5.80 vs 5.52 mm rms; even→odd hold-out 6.24 vs 6.27 mm).
- First saved with `--fix len` (k fit: 1.002). That put the depth wall a median 4.9 mm nearer the arm than the tag plane (D435 depth / k·PnP z = 0.985), so with the 5 mm contact offset and 1 mm tip clearance almost every contact plan was refused ("within the clearance of the wall") and follow lines failed ("can't follow along the wall"). k is barely determined by the contacts: held at the depth's 0.9876 the fit costs 5.91 vs 5.80 mm rms (hold-out 6.30 vs 6.24).
- **Saved with `python -m real.calibrate_tag_robot --fix len --k-from-depth`**: **5.9 mm rms, LOO 6.3 mm, axis 4.1°**; k = 0.9876 (from depth; JSON `k_from: depth`); offsets shoulder_lift −0.1, elbow_flex −6.5, wrist_flex −4.1, wrist_roll −3.0, rod_tilt +2.3°.
- rod_servo now lays the tag board frame onto the depth wall (`snap_to_wall`): normal = the wall's, origin along the camera ray onto it; the tags only place the target in the plane. Tags and wall more than 10° / 15 mm apart: board not used that frame; 15 frames in a row: the wall is re-acquired.
- The rest looks like contact noise, not a missing parameter: lateral rod / A-axis offsets did not lower it. B ≈ +90° captures are worse (6–11 mm) than B ≈ −90° (3–6 mm). The 4° axis error suggests the face was often not pressed flush.

The fit script gained the `arm` group (d_lift, d_elbow, d_wflex; `--fix arm` reproduces the old 11-parameter fit exactly) and `--min-tags`.

### Fit: [real/calibrate_tag_robot.py](real/calibrate_tag_robot.py)
- Model: the circle in the camera frame is c = k(R_n·x + t_n), in the base frame R·c + t. It must equal the FK rod-face center, with the rod's axis along the board's inward normal.
- 11 unknowns: camera→base R, t; tag scale k; dD, dL; B and A zero offsets. Levenberg-Marquardt in numpy (no scipy in the environment).
- Output: per-capture error and leave-one-out (LOO) error; parameters with standard deviations; an independent check of k against D435 depth; the B/A zero offsets converted into Homing_Offset tick changes.
- Saved to `calibration/tag_robot_calibration.json`. It does **not** overwrite the old `camera_robot_calibration.json` and does **not** modify the URDF.
- Options: `--fix kin|len|zero|arm|scale|cam` holds parameter groups fixed, `--exclude` drops bad captures, `--min-tags 2` keeps only two-tag captures, `--angle-weight` sets the angle weight (default 0.05 m/rad).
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
python -m tools.make_tag_board --measured-tag-mm 37 --measured-bar-mm 94   # JSON as printed
python -m tools.check_tag_board_print                  # tag size vs layout, from the camera (read-only)
python -m real.hover_test [--sim]                      # hover over a clicked circle: judge the calibration
python -m real.save_home_pose                          # pose the arm by hand first; rod-arm home
python -m real.rod_servo [--remote udp:5005 ...]       # the VS: follow a clicked board point at 5 mm
python -m real.rod_servo --self-test                   # offline
python -m real.collect_tag_calibration [--fresh]       # collect calibration contacts (turns torque off)
python -m real.calibrate_tag_robot [--fix kin] [--exclude N ...]
```

---

## 6. To do

1. **Camera calibration**: board printed (scaled ×0.94, JSON updated to 37.6 mm tags, see section 4); D435 on USB 3; servo registers checked. Still to do: glue the board to something rigid; make sure the camera is in its final mounting; collect ~40 captures; fit; then decide whether to update the URDF's D, L and the A/B zeros.
2. **Port the old scripts**: done so far are `rod_servo` (replaces tag_servo on the rod arm) and `save_home_pose`. **Re-save `calibration/home_pose.json` on the rod arm, then do the first real run of rod_servo.** Still to port: teleop, visual_servo (red circles), test_ik_real, test_path_planning_real, collect_calibration_data, print_current_pose, path_planning.
3. ~~**Teleop mapping**~~ done in `rod_servo` (2026-11-02, branch `rod-teleop`): TELEOP releases the target (backing out of a contact first), then `TeleopFollower(gripper=False)` drives all six joints from the leader: joints 1–4 as they are, B = leader roll − 177.27° (B's zero shift from the rewritten Homing_Offset; the old home's roll 85° → B −92°; outside B's range the nearer limit around the circle), rod_tilt = (grip − 50) / 50 × `--tilt-range-deg` (85; half-open handle = straight). Mapped in servo readings, then + the calibration offsets, inside the chain's narrowed limits. `RodSequencer.take_over` keeps the sequencer at the teleop command, so AUTO hands back (hold, home after `--home-after-s`, or back away from the wall first). No wall avoidance in teleop. Offline: `--self-test` teleop checks, and `main()` driven with a fake arm/camera and a loopback ground station (start/teleop/auto/stop/leader loss/SIGTERM). Not yet run on the real arm; the A direction (which way an opening handle tilts the rod) is unverified.
4. **Clamp B's commands**: hardware allows +95° but the working range ends at +5°. rod_servo and hover_test only command inside the URDF limits (the chain's narrowed limits). `move_to_home` and any future teleop do not: clamp B to [−95°, +5°] in the driver too.
5. **MuJoCo model**: update `so101_new_calib.xml` and friends for the new end effector.
6. **IK speed**: ~340 ms per solve; rod_servo plans in a worker process so the video keeps going, but on the Jetson a plan may take seconds.
7. **Git**: the model, driver, sliders and tag-board calibration are on `vs_april` (up to a87bdc9). The 2026-11-02 afternoon work (print scale, arm zero offsets, hover test, rod_servo) is on branch `rod-servo`. The first `rod-teleop` branch (rod_home_pose.json) was deleted; the new `rod-teleop` branches off `rod-servo` and carries the Jetson deployment below. The home is `home_pose.json` marked `"arm": "rod"`, now per setup and out of git.
8. **Jetson deployment (2026-11-02, branch `rod-teleop`)**: the rod arm is the only arm from now on. `compose.yaml`'s `servo` service and the Dockerfile's CMD run `rod_servo` (`--remote udp:5005 --video-out raw:5600 --display none`); the old `tag-servo` service is gone. The arm and camera calibration stay as on `rod-servo` (provisional `tag_robot_calibration.json`) until the arm is on the drone, then it is redone there. Safety as rod_servo: no start limit check, no driver clamp. `save_home_pose` uses the arm's by-id port. `rod_servo --perf-s` (default 5) prints the loop rate, ms per stage and plan times, to check whether the Jetson can run it next to VIO. Steps: build, save the home on the mount, run, compare the perf lines with VIO running and stopped.

---

## Appendix: other Q&A

- **Where is the DH table?** There isn't one in the repo. Kinematics come straight from each URDF `<joint>`'s `<origin xyz rpy>` and `<axis>`; `so101/ik.py` parses the URDF and chains them for FK. To change link lengths or the end effector, edit the URDF origins.
- **How to build a URDF without full CAD?** IK only needs each joint axis's position, direction and zero; shapes only matter for display and simulation. Keep the original CAD numbers for unchanged parts, measure the changed parts with calipers (preferably as changes relative to the original design), then fit away the remaining error with calibration data.
