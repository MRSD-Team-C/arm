#!/usr/bin/env bash
# Show real.visual_servo's annotated video (--video-out raw:PORT) on this Jetson's
# HDMI/DP output -- e.g. into a Herelink air unit -- straight through DRM: no
# desktop, no X, no JPEG. Scaling and color conversion run on the VIC (nvvidconv),
# so the CPU only copies frames.
#
#   sudo systemctl stop gdm        # DRM output needs the display free (desktop back on reboot,
#                                  #   or: sudo systemctl start gdm)
#   tools/hdmi_out.sh              # then start visual_servo with --video-out raw:5600
#
# Keeps reconnecting, so it can start before visual_servo and survive its restarts.
# Settings (environment): PORT (5600), IN_W x IN_H (1280x720, so101.camera_config's
# COLOR_MODE), OUT_W x OUT_H (1920x1080; Herelink takes 720p30, 1080p30 and 1080p60),
# FPS (30). Keep IN and OUT both 16:9 so ground station clicks map back exactly.
set -u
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
        ! nvdrmvideosink sync=false 2>&1 | grep -v "^$" | sed 's/^/hdmi_out: /'
    sleep 1   # visual_servo not up yet, or restarted
done
