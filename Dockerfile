# Runtime image for the real-arm scripts (real/rod_servo.py) on a Jetson Orin
# Nano -- or any arm64 / x86-64 Linux box. CPU only: nothing here runs on the GPU
# (torch is only imported by LeRobot's motor driver), so this is plain Debian, not
# an L4T image, and needs no nvidia runtime. Every dependency is a prebuilt wheel,
# so cross-building on an x86 desktop under QEMU is quick:
#
#   docker buildx build --platform linux/arm64 -t <registry>/so101-servo --push .
#
# Run it with compose.yaml (devices, calibration volume, restart policy).
FROM python:3.12-slim-trixie

# pyrealsense2's wheel links against the system libusb and libudev; ffmpeg (with
# libx264) encodes rod_servo's H.264 video (--h264-port).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libusb-1.0-0 libudev1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# CPU torch from PyTorch's index first, so LeRobot doesn't pull the CUDA build.
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 \
        --index-url https://download.pytorch.org/whl/cpu

# LeRobot is pinned to the commit the desktop setup runs (unreleased, past 0.6.1:
# it has lerobot.robots.so_follower).
RUN pip install --no-cache-dir \
        "lerobot[feetech] @ https://github.com/huggingface/lerobot/archive/9a6bb61043bac8c14353fcb6ea513b7473c118e3.tar.gz" \
        pyrealsense2==2.58.4.10922 \
        pymavlink==2.4.50

WORKDIR /app
COPY models models
COPY so101 so101
COPY real real
COPY tools tools
# calibration/ is per arm and per camera mount: compose.yaml mounts it from the host.

ENV PYTHONUNBUFFERED=1
# numpy's OpenBLAS threads made the wall fit (16k depth points x 60-300 planes)
# slower and much hungrier on the Jetson: 34 ms on 4.7 cores vs 13.5 ms on one.
# rod_servo's other work is small matrices; the planner is its own process.
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CMD ["python", "-m", "real.arm_guard", "--", "--remote", "udp:5005", "--h264-port", "5600", "--stream-port", "8080", "--display", "none", "--plan-log", "logs"]
