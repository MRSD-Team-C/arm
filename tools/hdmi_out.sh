#!/usr/bin/env bash
# Show annotated video in an accelerated X11 window.
# Keep GNOME/GDM running: AnyDesk needs the graphical desktop.
# Do not switch to nvdrmvideosink or stop gdm; direct DRM output conflicts
# with GNOME display ownership.
#
# For the Herelink controller's own screen (QGC): the desktop, with this window,
# goes out of the DisplayPort into the air unit's HDMI 1. The ground station
# doesn't need it -- it gets the video over the IP link (rod_servo --h264-port).
# The servo must also send raw frames: add --video-out raw:5600 to its command.
#
#   systemd-run --user --unit=hdmi-out ~/arm/tools/hdmi_out.sh
#
# Keeps reconnecting, so it can start before visual_servo and survive its restarts.
# Settings (environment): PORT (5600), IN_W x IN_H (1280x720, so101.camera_config's
# COLOR_MODE), OUT_W x OUT_H (1920x1080; Herelink takes 720p30, 1080p30 and 1080p60),
# FPS (30). Keep IN and OUT both 16:9 so ground station clicks map back exactly.
set -u
export DISPLAY=${DISPLAY:-:0}
export XAUTHORITY=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
PORT=${PORT:-5600}
IN_W=${IN_W:-1280} IN_H=${IN_H:-720} FPS=${FPS:-30}
OUT_W=${OUT_W:-1920} OUT_H=${OUT_H:-1080}

echo "hdmi_out: waiting for raw ${IN_W}x${IN_H} frames on 127.0.0.1:${PORT}, showing ${OUT_W}x${OUT_H}"
while true; do
    # Quietly wait for visual_servo to listen, instead of a GStreamer error every second.
    until (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do sleep 1; done
    echo "hdmi_out: visual_servo is up -- showing its video"
    gst-launch-1.0 -q \
        tcpclientsrc host=127.0.0.1 port="$PORT" \
        ! rawvideoparse width="$IN_W" height="$IN_H" format=bgrx framerate="$FPS/1" \
        ! queue max-size-buffers=2 leaky=downstream \
        ! nvvidconv ! "video/x-raw(memory:NVMM),width=$OUT_W,height=$OUT_H,format=RGBA" \
        ! nvegltransform ! nveglglessink winsys=x11 sync=false 2>&1 | grep -v "^$" | sed 's/^/hdmi_out: /'
    sleep 1   # visual_servo not up yet, or restarted
done
