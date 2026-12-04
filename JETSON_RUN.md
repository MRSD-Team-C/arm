# Running the rod arm from the laptop over Herelink

## 1. Start the arm (on the Jetson)

```
ssh jetson                  # ~/.ssh/config: Host jetson, HostName 192.168.144.20, User <the Jetson's login>
cd ~/arm
git checkout main && git pull
HOVER_MAVLINK_URL=none docker compose build servo
HOVER_MAVLINK_URL=none docker compose run -d --name arm-servo --rm servo
docker logs -f arm-servo
```

`HOVER_MAVLINK_URL=none` only satisfies compose.yaml (until its fix is pulled, every
compose command wants the variable set); it means nothing to the arm. Never build
in flight: the build takes the CPU that VIO runs on.

The arm's D435 must be on USB 3. Check with
`lsusb -t | grep -B1 uvc`: 5000M is fine. 480M means USB 2, and rod_servo fails
with `Couldn't resolve requests`. Replug it firmly, use a USB 3 cable, and don't
go through a USB 2 hub.

## 2. Ground station (on the laptop)

```
cd ~/arm
conda activate lerobot
python -m real.ground_station
```

Press START, then click a point on the board.

## 3. Drone hover, dry run, watched live (nothing sent to PX4)

wall_hover computes the commands it would send and logs them; with `--dry-run` it
sends PX4 no setpoints and no mode change (no OFFBOARD, no switch back to Position),
only a 1 Hz heartbeat and, once, the rates it wants position / attitude at. Without
`--dry-run` it flies the drone: never leave it out here. Everything below on the
ground, before take-off.

**Jetson: image and old containers.** The same image as the arm (step 1 builds it).
An old wall-hover runs the old image, and its name blocks a new one ("Conflict. The
container name "/wall-hover" is already in use"):

```
docker ps -a --format "{{.Names}}  {{.Status}}  {{.Image}}"
docker inspect -f '{{.Config.Cmd}}' wall-hover
docker stop wall-hover; docker rm wall-hover
```

**Jetson: wall_hover, dry run.** After arm-servo (step 1) is up:

```
CUBE=/dev/serial/by-id/usb-CubePilot_CubeOrange+_0-if00
HOVER_MAVLINK_URL=$CUBE docker compose run -d --name wall-hover --rm wall-hover \
  python -m real.wall_hover --mavlink $CUBE --log logs --dry-run \
  --depth-ki 0 --tag-ki 0 --max-step-m 0.15 --approach-speed 0 --max-err-m 0.6
docker logs wall-hover 2>&1 | head
docker logs wall-hover 2>&1 | grep log:
```

- `--depth-ki 0 --tag-ki 0`: no integrator. The drone doesn't follow, so it would
  only wind up and the command would stop meaning "this far back".
- `--max-step-m 0.15`: a wider clamp, nothing is sent anyway.
- `--approach-speed 0`: hold the distance it was clicked at (else the depth
  reference ramps to 0.5 m and there's a depth command with the drone still).
- `--max-err-m 0.6`: believe the tag up to 60 cm off the click point (default 30 cm).
  In the flight of 2026-11-22 the drone drifted 30-85 cm and the tag was held
  ("tag error 3xx mm: not believed") exactly when it was furthest off.

Not one byte to PX4 at all (no PX4 position then: no blue dot in hover_viz):
`HOVER_MAVLINK_URL=none ... python -m real.wall_hover --mavlink none --log logs --dry-run ...`

Try arming once on the ground with the USB cable in and wall-hover running: PX4
must not refuse it.

**Laptop: watch it live** (next to the ground station, both in `~/arm`, `conda
activate lerobot`):

```
python -m real.hover_viz --range-cm 30 --strip-cm 25 --record logs/hover-live.mp4
```

It subscribes to 192.168.144.20:5008 over Herelink. On the Jetson,
`docker logs wall-hover 2>&1 | grep hover_viz` then shows "streaming to
192.168.42.x". Stuck on "waiting for wall_hover": the laptop's route
(`ip route | grep 192.168.144`, empty: add it), then
`docker ps` on the Jetson. `f` full screen, `q` quit. `--range-cm 30 --strip-cm 25`:
offsets in flight are bigger than the default ±15 / ±10 cm.

**Flying it.** Fly to the wall in Position (or Hold) mode, board in view, press
HOVER. Push the drone off the hold point one axis at a time: about 10 cm, hold 3 s,
back; stay within ±20 cm. HOVER OFF before pulling away. A tag lost for 3 s ends the
session: press HOVER again.

**Afterwards.** Landed:

```
docker stop wall-hover
docker stop -t 150 arm-servo
ls -lt ~/arm/logs/hover-*.jsonl | head -3
```

On the laptop:

```
mkdir -p logs/flight-<date>
scp 'jetson:~/arm/logs/hover-<UTC date>-*.jsonl' logs/flight-<date>/
```

## 4. Stop the arm (on the Jetson)

```
docker stop wall-hover
docker stop -t 150 arm-servo
```

Never use `docker kill`, because it skips the step home.
