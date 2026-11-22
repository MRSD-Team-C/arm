# Running the rod arm from the laptop over Herelink

The quick commands. ROD_ARM_GUIDE.md and README.md ("Jetson + Herelink
deployment") explain them.

```
laptop 192.168.42.x --USB tether-- Herelink controller 192.168.42.129
        ... Herelink ground .11 / air unit .10 ...
Jetson 192.168.144.20 (enP8p1s0, Ethernet to the air unit)
```

## 1. Jetson network

The NM profile `laptop-direct` already has the address 192.168.144.20 and the
route back to the laptop, so normally there is nothing to do. Check:

```
ip -br addr show enP8p1s0              # UP, with 192.168.144.20/24
ip route | grep 192.168.42             # 192.168.42.0/24 via 192.168.144.11
```

If either one is missing (Ethernet was unplugged, the profile went down):

```
sudo nmcli con up laptop-direct
# or by hand:
sudo ip addr add 192.168.144.20/24 dev enP8p1s0
sudo ip route add 192.168.42.0/24 via 192.168.144.11
```

## 2. Laptop network

Connect the Herelink controller over USB, turn on USB tethering, and keep QGC
running. The tethering interface gets a new name (`enx...`) every time
tethering restarts, and the route to the Jetson is lost with it. So check this
every time before debugging anything else:

```
ip route | grep 192.168.42             # shows the current enx... interface
ip route | grep 192.168.144            # empty -> add it:
sudo ip route add 192.168.144.0/24 via 192.168.42.129 dev <enx...>
ping 192.168.144.20                    # ~20 ms
```

## 3. Start the arm (on the Jetson)

```
ssh teamc@192.168.144.20               # or over WiFi: its IP changes, see `hostname -I`
cd ~/arm
git pull && docker compose build servo # after every code change: the code is baked into the image
docker compose run -d --name arm-servo --rm servo
docker logs -f arm-servo               # optional: "At home. Waiting for start from the ground station."
```

The arm's D435 must be on USB 3. Check with
`lsusb -t | grep -B1 uvc`: 5000M is fine. 480M means USB 2, and rod_servo fails
with `Couldn't resolve requests`. Replug it firmly, use a USB 3 cable, and don't
go through a USB 2 hub.

## 4. Ground station (on the laptop)

```
cd ~/arm
conda activate lerobot
python -m real.ground_station
# defaults: --video udp://0.0.0.0:5600 (H.264), --link udp:192.168.144.20:5005,
#           leader arm for TELEOP if it is plugged in
# MJPEG instead: --video http://192.168.144.20:8080/stream.mjpg
```

Press START, then click a point on the board.

## 4b. Drone hover, dry run, watched live (nothing sent to PX4)

On the Jetson, after the servo (same image: `docker compose build servo` covers it):

```
HOVER_MAVLINK_URL=/dev/ttyXXX docker compose run -d --name wall-hover --rm wall-hover \
  python -m real.wall_hover --mavlink /dev/ttyXXX --log logs --dry-run \
  --depth-ki 0 --tag-ki 0 --max-step-m 0.15 --approach-speed 0
```

(No integrator: the drone doesn't follow, so it would only wind up. A wider clamp:
nothing is sent anyway. No approach: hold the distance it was clicked at.)

On the laptop, next to the ground station:

```
python -m real.hover_viz               # subscribes to 192.168.144.20:5008 over Herelink
python -m real.hover_viz --replay logs/hover-<time>.jsonl            # afterwards (scp the log over)
python -m real.hover_viz --replay LOG --headless --record hover.mp4  # to a video
```

Fly to the wall in Position mode, press HOVER, then push the drone off the hold
point one axis at a time (10 cm, hold 3 s, back). `f` makes the window full screen.

## 5. Stop the arm (on the Jetson)

```
docker stop -t 150 arm-servo           # the arm backs out, steps home, then torque is released
```

Never use `docker kill`, because it skips the step home.
