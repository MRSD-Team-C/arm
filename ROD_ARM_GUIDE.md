# Rod arm: calibration and operation

Short how-to for the SO-101 with the rod end effector (servo A + straight rod,
`models/so101_rod.urdf`), the D435 and the printed tag board. Design notes and
history are in [WRIST_ROD_NOTES.md](WRIST_ROD_NOTES.md); running it on the Jetson
from the laptop over Herelink (with the drone hover) is in [JETSON_RUN.md](JETSON_RUN.md);
the older scripts and the deployment details are in [README.md](README.md).

```bash
conda activate lerobot     # every command below
```

## 1. Once per setup

| What | How |
|---|---|
| Motor calibration file | lerobot loads `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`; `calibration/lerobot/` is the backup. Keep them identical, or `connect()` writes the stale one back to the servos. Never rerun the full lerobot calibrate (joints 1-4 would stop matching the URDF). |
| Rod length | `L` = servo A's axis to the rod's face, in `models/so101_rod.urdf` (`rod_tip_joint` origin z, and the `rod_link` cylinder). Now **75 mm**. Change it there first if the rod changes, then recalibrate. |
| Home pose | Torque off, pose the arm by hand clear of everything, wrist_roll near -90 deg: `python -m real.save_home_pose`. Redo after remounting the arm. |
| Target wall | `calibration/wall_board.pdf` (`python -m tools.make_tag_board --wall`): 4 Tabloid pages (US 11 x 17 in, landscape), glued TL TR / BL BR (863.6 x 558.8 mm; each page shows its name and which side is up). Each sheet: four 50 mm tags (ids 10-25) at its quarter points, a 215.9 x 139.7 mm grid that runs on across the seams, and one 140 mm circle (C1-C4) between them, filled light blue to be seen from afar (light gray in black and white), with a white 10 mm face ring at its center. Larger than the camera's view, so tags stay in it while the drone moves. The visual servo (`rod_servo`, `tools.measure_wall_distance`) works on this wall only. Print on Tabloid at 100 % ("actual size", no fit-to-page); check on each sheet the 100 mm bar, the 50 mm tags and the tag's black edge 82.95 mm from the left/right paper edge, 44.85 mm from the top/bottom (`python -m tools.check_tag_board_print` reads the tag size from the camera). If they differ, `python -m tools.make_tag_board --wall --measured-tag-mm <tag> --measured-bar-mm <bar>` (rewrites only `wall_board.json`; each sheet scaled about its center). **Gluing**: align the printed marks, not the paper edges (a printer may shift its content by a millimeter or two): the four quarter rings at the seam cross make two whole rings, and at each seam's outer end the two half circles make one circle with a straight line through it. Let the paper overlap or gap where the marks ask for it. Flat on a flat wall. No recalibration: k is the camera's. |
| Calibration board | `calibration/target_board.pdf` (`python -m tools.make_tag_board --target`): the A4 board for calibration only -- `collect_tag_calibration` and its check `hover_test` use it: two 40 mm tags 130 mm apart on the top row; below them 2 rows of 5 circles (i = -1..3, j = -1, -2), 60 mm grid, 40 mm across with the 10 mm face ring. Glue it flat to something rigid (glass, acrylic, aluminium). The current print is at 0.94: 37.6 mm tags (`--target --measured-tag-mm 37.6 --measured-bar-mm 94`). |
| Camera | D435 on a USB 3 port (USB 2 can't run the color + depth modes). `rod_servo` uses the camera's auto exposure by default (`so101/camera_config.py`); a fixed short one fights motion blur, e.g. 0.5 ms (`ARM_COLOR_EXPOSURE=5`) with gain 128 -- too dark in places (mean gray 37-40) on 2026-11-10 ( units 0.1 ms, checked: 500 drops the camera to 20 fps). In good indoor light 5 ms (`50`) gave a mean gray of 94 at 30 fps (auto exposure: 113); 0.5 ms is ten times darker before the gain. Tune it where you fly: `python -m tools.realsense_viewer --width 1280 --height 720 --exposure 50 --gain 128` (sharp tags while moving, mean gray above ~40), then set `ARM_COLOR_EXPOSURE` / `ARM_COLOR_GAIN` (passed through by `compose.yaml`; `auto` for auto exposure). The calibration scripts keep the camera's auto exposure. Geometry is unchanged: no recalibration. |

## 2. Calibration (camera -> base, joint zero offsets)

Redo it whenever the camera or the arm's mount moves, or the rod changes.

**Collect** (~40-60 captures):

```bash
python -m real.collect_tag_calibration --fresh   # --fresh: start over (old file kept as .bak)
```

Hold the arm, press Enter (the torque goes off). For each capture: click the
circle you will touch, press the rod's face **flat** on it covering the inner
ring, hold still, SPACE. `u` undoes, `q` saves and quits.

- Board fixed (clamped), not hand-held; both tags in view where possible.
- Cover all 10 circles, 2-3 wrist poses each (rod_tilt both ways, wrist_roll varied).
- 3-4 board poses: flat, tilted ~30 deg two ways, near, far.
- The screen numbers captures from 1 (#26 = file index 25).
- **Close the collector before editing `tag_calibration_points.json` by hand**: on
  quit it writes back the points it holds.

**Fit**:

```bash
python -m real.calibrate_tag_robot --fix len        # fit and save calibration/tag_robot_calibration.json
python -m real.calibrate_tag_robot --fix len --no-save --exclude 25 49   # try leaving captures out
```

- `--fix len` holds D (120 mm) and L at the URDF's. k (tag scale) comes from the
  D435 depth by default, so the tag plane and the depth wall agree (rod_servo
  plans contacts on the depth wall); `--k-fit` fits it instead.
- `--exclude` takes the indices of the fit table's `#` column (0-based, as in the
  file). A capture far above the rest (tens of mm, flagged `<--`) usually had the
  wrong circle clicked.
- Expect position rms ~4-5 mm, LOO ~4-5 mm, axis ~4 deg (2026-11-15, target board,
  61 captures less #56: 4.22 / 4.46 / 3.70, k 0.9886). A capture that saw one tag
  only, or with the face not flush, is the usual outlier.

**Check**:

```bash
python -m real.hover_test --sim    # the green model rod should sit on the real one in the video
python -m real.hover_test          # click a circle, g: hovers 20 mm above it; [ / ] lower / raise
```

## 3. Running the visual servo

```bash
python -m real.rod_servo --plan-log logs                          # local window
python -m real.rod_servo --remote udp:5005 --display none         # with real.ground_station
python -m real.arm_guard -- --remote udp:5005 --display none      # same, home even if rod_servo crashes
```

It reads `calibration/wall_board.json`, the 2 x 2 wall (`--board` for another
JSON of it, e.g. as measured; the calibration from the A4 board carries over: k is
the camera's, as long as each JSON gives its own tags as printed). Any tags of the board in view place the target, also while the target
itself is out of view. Each frame it searches only windows around the 3 tags
predicted nearest the target (the whole frame only after losing the board), and
lays the board onto the depth wall where those tags are, not at the board's origin.

Window controls: click a circle or board point = target; `0` / `r` release;
`w` drop and re-acquire the wall; Esc back out, go home, quit.

Useful options (defaults): `--contact-offset 0.008` (rod face to board at
contact, m), `--standoff 0.05`, `--clearance 0.03` (arm body to wall),
`--max-angle-deg 8`, `--follow-m 0.005`, `--jump-m 0.05`, `--home-after-s 3`.

**What it does**: plans a wall-safe path to 5 cm out along the board normal,
goes straight in to the contact offset, follows the board while it moves,
backs out on a jump. A target moving on the way there is re-aimed without
stopping (local IK, ~5 ms, at most every 0.2 s); where that fails and the target
moved more than `--replan-m` / `--replan-deg` (2 cm / 5 deg) it is replanned on
the move ("target moved -- replanning on the move"): the arm goes on meanwhile,
and the new plan is joined from wherever it is by then ("joined on the move"). It
stops to replan only when the wall comes into the rest of its path. A new target
drops the plan for the old one at once (not computed any further), and a point out
of the arm's reach is turned down before any IK ("pre-check"). Speeds are by the
clock, not a step a frame: `--speed-deg-s 50` along transits and home,
`--line-speed-deg-s 20` on the straight lines into and at the wall. Board out of view: holds, then backs out and steps home
after 3 s. The target and the contact distance are taken on the depth wall;
the tags only place the point within it.

**What to watch**

| Where | Line | Meaning |
|---|---|---|
| HUD | `tags vs depth wall: x mm, y deg` | At the tags in view, as checked. Should be within a few mm / deg (still, 3 tags: ~1 mm, 0.2 deg; 1 tag: ~2 mm, 2 deg). Past 25 mm / 12 deg (`WALL_AGREE_M` / `WALL_AGREE_DEG`): `-- disagree, board not used`. |
| Terminal | `disagree: ... mm, ... deg ...; this frame's tags alone ...; tags [...], arm <state>` | Why a frame was not used (at most once a second). The filtered numbers off but the frame's own fine: the wall or camera moved faster than the filter follows. Both off with 1 tag: that tag's tilt (occluded, blurred). Distance off with all tags: the depth wall is on something else (re-acquired after 15 frames). |
| HUD | `model face: ... off the surface` | Where the model (from the joint readings) puts the rod. |
| Terminal | `settled -- face X mm off the wall ... command - reading deg [...]` | Once per contact: the real gap by the readings, and each joint's sag. |
| Terminal | `WARNING: command past the joint limits, clamped` | A command was cut at a joint limit. |
| Terminal | `perf: ... fps / ms per stage / plans \| search % gray` | Every 5 s (`--perf-s`). `search %`: share of the image searched for tags (whole frame = 100 after a loss). `gray`: the image's mean; below ~40 the fixed exposure is too dark. |

## 4. Troubleshooting

| Symptom | Likely cause / what to do |
|---|---|
| Many targets refused: "within the clearance of the wall" | Tag plane and depth wall disagree: check the HUD line; recalibrate with the default (k from depth). |
| Rod lands low / presses on an upward-facing board | Gravity sag (wrist_flex has no integral gain). Check the `settled` lines; raise `--contact-offset` meanwhile. |
| "the rod only gets within N deg of the normal" | The arm can't face that point squarely (reach, wrist range): pick another point or move the board. |
| Arm goes limp, servo LEDs blink, "There is no status packet" for all ids | Servo power dropped / overload protection (e.g. a collision). Check the arm, power-cycle the servos. Software can't move it then. |
| Slow plans (seconds) | IK restarts on hard or unreachable targets; see `--plan-log` and `tools/bench_plan.py`. |

## 5. Offline checks

```bash
python -m real.rod_servo --self-test     # sequencer, wall snap, escape, teleop (no hardware)
python -m so101.ik --rod                 # IK self-test on the rod chain
python -m tools.bench_plan run --label <name>            # planning time vs bench/baseline.json
python -m tools.bench_plan compare bench/baseline.json bench/<name>.json
```
