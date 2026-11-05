# Rod arm: calibration and operation

Short how-to for the SO-101 with the rod end effector (servo A + straight rod,
`models/so101_rod.urdf`), the D435 and the printed tag board. Design notes and
history are in [WRIST_ROD_NOTES.md](WRIST_ROD_NOTES.md); the older scripts and the
Jetson deployment are in [README.md](README.md).

```bash
conda activate lerobot     # every command below
```

## 1. Once per setup

| What | How |
|---|---|
| Motor calibration file | lerobot loads `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`; `calibration/lerobot/` is the backup. Keep them identical, or `connect()` writes the stale one back to the servos. Never rerun the full lerobot calibrate (joints 1-4 would stop matching the URDF). |
| Rod length | `L` = servo A's axis to the rod's face, in `models/so101_rod.urdf` (`rod_tip_joint` origin z, and the `rod_link` cylinder). Now **75 mm**. Change it there first if the rod changes, then recalibrate. |
| Home pose | Torque off, pose the arm by hand clear of everything, wrist_roll near -90 deg: `python -m real.save_home_pose`. Redo after remounting the arm. |
| Board | `calibration/target_board.pdf` (`python -m tools.make_tag_board --target`): two 40 mm tags 130 mm apart on the top row; below them 2 rows of 5 circles (i = -1..3, j = -1, -2), 60 mm grid, 40 mm across with the 10 mm face ring. The same print is used for calibration, `hover_test` and `rod_servo`; glue it flat to something rigid (glass, acrylic, aluminium). Print at 100 % ("actual size"), measure the tags and the 100 mm bar; if they differ, `python -m tools.make_tag_board --target --measured-tag-mm <tag> --measured-bar-mm <bar>` (rewrites only `target_board.json`). The current print is at 0.94: 37.6 mm tags. The older 13-circle `tag_board.pdf` still works with `--board calibration/tag_board.json`. |
| Camera | D435 on a USB 3 port (USB 2 can't run the color + depth modes). |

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
- Expect position rms ~4-6 mm, LOO ~5-6 mm, axis ~4-6 deg (2026-11-04, target board,
  56 captures less #21: 4.3 / 4.6 / 5.6). A capture that saw one tag only is the usual outlier.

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

**Recording a run** (on the ground station's computer only; the robot just sends its
log records over the link):

```bash
python -m real.ground_station --record              # logs/ground-<time>.mp4 + .jsonl
python -m tools.bench_plan stats logs/ground-<time>.jsonl --csv logs/targets.csv
```

The `.mp4` is the window as shown (video and buttons), H.264, and plays even if the
ground station was killed. The `.jsonl` holds rod_servo's run log (every plan with
its time and CPU, targets picked and released, states, perf every `--perf-s`) and the
ground station's commands. `stats` prints per target its plans, the time from the pick
to the contact, re-aims, the settled gap, the outcome and where it is in the video,
then plan times, the loop's re-plans, gaps and fps / CPU. `--record-fps 0`: the log
only. Locally (MJPEG, no ffmpeg needed):

```bash
python -m real.rod_servo --remote udp:5005 --stream-port 8080 --stream-width 1280 --stream-quality 80 --display none
python -m real.ground_station --link udp:127.0.0.1:5005 --video http://127.0.0.1:8080/stream.mjpg --record
```

It reads `calibration/target_board.json`, the board the calibration is collected
on (`--board` for another layout; k is the camera's, so a calibration carries over
to another board as long as each board's JSON gives its own tags as printed).

Window controls: click a circle or board point = target; `0` / `r` release;
`w` drop and re-acquire the wall; Esc back out, go home, quit.

Useful options (defaults): `--contact-offset 0.008` (rod face to board at
contact, m), `--standoff 0.05`, `--clearance 0.03` (arm body to wall),
`--max-angle-deg 5`, `--home-after-s 3`.

**What it does**: plans a wall-safe path to 5 cm out along the board normal,
goes straight in to the contact offset, follows the board while it moves,
backs out on a jump. A target moving on the way there is re-aimed without
stopping (local IK, ~5 ms, at most every 0.2 s); the arm only stops to replan
(the terminal's "target moved -- replanning", 1-3 s) when that fails and the
target moved more than `--replan-m` / `--replan-deg` (2 cm / 5 deg). Board out of view: holds, then backs out and steps home
after 3 s. The target and the contact distance are taken on the depth wall;
the tags only place the point within it.

**What to watch**

| Where | Line | Meaning |
|---|---|---|
| HUD | `tags vs depth wall: x mm, y deg` | Should be within a few mm / deg. Large: recalibrate, or the board isn't flat. |
| HUD | `model face: ... off the surface` | Where the model (from the joint readings) puts the rod. |
| Terminal | `settled -- face X mm off the wall ... command - reading deg [...]` | Once per contact: the real gap by the readings, and each joint's sag. |
| Terminal | `WARNING: command past the joint limits, clamped` | A command was cut at a joint limit. |
| Terminal | `perf: ... fps / ms per stage / plans` | Every 5 s (`--perf-s`). |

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
python -m tools.bench_plan stats logs/ground-<time>.jsonl     # a recorded run's numbers (also plans-*.jsonl)
```
