# Updated Endoscopy Demo — standalone image.
#
# Based on the SAME DL Streamer / OpenVINO 2026.1 base that the existing
# `surgical-pipeline` container uses, because its GPU runtime is already proven
# to run OpenVINO GPU inference on the target hardware (ARL/PTL). Building our
# own GPU stack on plain Ubuntu mismatched the driver and crashed
# `compile_model("GPU")` — so we reuse the known-good base and only add OpenCV.
#
# This image already ships: Python 3, OpenVINO 2026.x (+ GPU plugin & drivers),
# numpy, and pypylon. We add OpenCV (with X11 display libs) on top.
#
# Runtime needs (see Makefile): /dev/dri passthrough, X11 socket for display,
# and (for Basler) /dev/bus/usb + the USB cgroup rule.
 
# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

FROM intel/dlstreamer-pipeline-server:2026.3.0-ubuntu24-rc4
 
# Build proxy: pass with --build-arg http_proxy=... (docker-compose.yaml does this).
# The *_proxy / *_PROXY names are Docker predefined build args, so RUN steps see
# them but they are NOT written to the image config or `docker history`. Do not
# declare them with ARG/ENV here, or the build host's proxy ships in the image.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
 
USER root

# The 2026.3.0 base ships OpenVINO under /opt/intel/openvino/python but no longer
# puts it on PYTHONPATH, so `import openvino` fails without this.
ENV PYTHONPATH=/opt/intel/openvino/python:${PYTHONPATH}
 
# OpenCV runtime libs (libgl/glib for cv2 + its window, libusb for pypylon).
# Do NOT reinstall openvino/numpy — they come from the base image and must not
# be overridden (that version mismatch is what broke the GPU path).
#
# Strip any apt source that points at apt.repos.intel.com first: NO_PROXY covers
# .intel.com, so apt would try a direct connection and time out behind the
# corporate proxy. We only pull these libs from Ubuntu's repos, so dropping it is
# safe. As of the 2026.3.0-ubuntu24 base the Intel graphics packages come from the
# kobuk-team launchpad PPA (ppa.launchpadcontent.net), which IS proxy-reachable,
# so this usually removes nothing -- the loop + `|| true` just keeps the build
# green when no source matches (a bare `grep | xargs` pipeline exits non-zero and,
# under `set -o pipefail`, would fail the build).
RUN for f in $(grep -rlE 'apt\.repos\.intel\.com' /etc/apt 2>/dev/null || true); do rm -f "$f"; done \
    && apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libusb-1.0-0 libsm6 libice6 \
        libglfw3 libglx-mesa0 libgl1-mesa-dri libopengl0 libglx0 libglvnd0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir opencv-python glfw PyOpenGL
 
# pypylon usually ships in the base image; install only if missing.
RUN python3 -c "import pypylon" 2>/dev/null || pip install --no-cache-dir pypylon

# Fail the build (not the container) if a core runtime module is missing.
RUN python3 -c "import openvino, numpy, cv2; print('openvino', openvino.__version__)"
 
# --- App ---------------------------------------------------------------------
WORKDIR /app
COPY src/app.py src/detector.py src/sources.py src/config.py src/display.py src/vsync.py /app/
 
# Runtime config (MODEL / DEVICE / SOURCE / SOURCE_ARG / ...) is NOT baked in:
# defaults live in src/config.py and are supplied at run time by the Makefile /
# docker-compose (environment + CLI flags). Override with `docker run -e ...`.
 
ENTRYPOINT ["python3", "app.py"]
 