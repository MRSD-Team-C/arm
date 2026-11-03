# Jetson desktop on a virtual screen (AnyDesk without taking the Herelink video)

> **Not needed any more (2026-11-02):** the arm's video now goes to the ground
> station over Herelink's IP link (`rod_servo --stream-port 8080`, see README),
> not out of the DisplayPort, so the desktop and AnyDesk can run at any time.
> Keep this only for the HDMI route (`--video-out raw:5600` + `hdmi_out.sh`), or
> to **Revert** a Jetson that still has the dummy config.
>
> ⚠️ **Not working (tested 2026-11-02).** With the config below Xorg loads
> the dummy driver, but at startup it still opens the DRM devices through
> systemd-logind (`/var/log/Xorg.0.log`: "got fd for /dev/dri/card0 ... falling
> back to .../13800000.display/drm/card1"). `nvdrmvideosink` then fails with
> `not-negotiated`, even on a test pattern, so `hdmi_out.sh` shows nothing. Until
> this is solved: **stop gdm (`sudo systemctl stop gdm`) whenever the arm's video
> must reach the ground station**, or use **Revert** below.

The Jetson's DisplayPort (DP-1) feeds the Herelink air unit's HDMI 1, and the
ground station shows whatever comes out of it. `tools/hdmi_out.sh` puts the arm's
video there through DRM. But AnyDesk needs an X desktop: when gdm runs with the
stock config, Xorg (nvidia driver) takes DP-1, so the ground station shows the
Jetson desktop instead of the arm, and `hdmi_out.sh` can't output at all.

The fix below runs Xorg on the `dummy` driver: the desktop lives on a virtual
1920x1080 screen that AnyDesk can see, and DP-1 stays free for `hdmi_out.sh`.
Both work at the same time, and gdm no longer has to be stopped before
`hdmi_out.sh`.

Costs:
- A monitor plugged into the Jetson shows no desktop (only AnyDesk does).
- The desktop is drawn by the CPU (no GPU). Idle it is cheap; an active AnyDesk
  session takes CPU from VIO and the arm, so don't use AnyDesk in flight.

Both procedures restart gdm: the current AnyDesk session drops and every
program running in the desktop closes. VIO and the arm run in Docker and are
not affected, but stop them first anyway if they are running.

## Apply (desktop on the virtual screen)

Run on the Jetson. The backup of the stock config is made only once, so running
this again never overwrites it.

```bash
sudo apt install -y xserver-xorg-video-dummy
[ -e /etc/X11/xorg.conf.nvidia ] || sudo cp /etc/X11/xorg.conf /etc/X11/xorg.conf.nvidia
[ -e /etc/X11/xorg.conf.d/tegra-drm-outputclass.conf ] && \
    sudo mv /etc/X11/xorg.conf.d/tegra-drm-outputclass.conf /etc/X11/tegra-drm-outputclass.conf.disabled
sudo tee /etc/X11/xorg.conf > /dev/null <<'EOF'
# Desktop on a virtual 1920x1080 screen (AnyDesk); DP-1 stays free for
# tools/hdmi_out.sh -> Herelink. Stock config: /etc/X11/xorg.conf.nvidia.
# See JETSON_DESKTOP.md in the arm repo to revert.
Section "ServerFlags"
    Option "AutoAddGPU" "false"
EndSection
Section "Device"
    Identifier "Dummy"
    Driver     "dummy"
    VideoRam   256000
EndSection
Section "Monitor"
    Identifier  "Virtual"
    HorizSync   5.0-1000.0
    VertRefresh 5.0-200.0
    Modeline    "1920x1080" 148.50 1920 2008 2052 2200 1080 1084 1089 1125
EndSection
Section "Screen"
    Identifier   "Screen0"
    Device       "Dummy"
    Monitor      "Virtual"
    DefaultDepth 24
    SubSection "Display"
        Depth 24
        Modes "1920x1080"
    EndSubSection
EndSection
Section "ServerLayout"
    Identifier "Layout0"
    Screen     "Screen0"
EndSection
EOF
sudo systemctl restart gdm
```

## Check

```bash
grep -E 'LoadModule: "(dummy|nvidia)"' /var/log/Xorg.0.log      # expect dummy, no nvidia
systemctl is-active gdm                                          # active
systemd-run --user --unit=hdmi-out ~/arm/tools/hdmi_out.sh       # if it isn't running yet
```

Then, with gdm still running:
1. Start the arm (`docker compose run -d --name arm-servo --rm servo`): the
   ground station shows the arm's video, not the desktop.
2. Connect with AnyDesk: it shows a 1920x1080 desktop.

## Revert (stock desktop on DP-1)

```bash
sudo cp /etc/X11/xorg.conf.nvidia /etc/X11/xorg.conf
[ -e /etc/X11/tegra-drm-outputclass.conf.disabled ] && \
    sudo mv /etc/X11/tegra-drm-outputclass.conf.disabled /etc/X11/xorg.conf.d/tegra-drm-outputclass.conf
sudo systemctl restart gdm
grep -E 'LoadModule: "(dummy|nvidia)"' /var/log/Xorg.0.log      # expect nvidia
```

After reverting, the desktop is on DP-1 again: stop gdm
(`sudo systemctl stop gdm`) before `hdmi_out.sh`, or the ground station shows
the desktop. The `xserver-xorg-video-dummy` package can stay installed; it is
unused with the stock config.
