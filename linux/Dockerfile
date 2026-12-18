# Build and run environment for the Linux port of Nibbler (DGX Spark, GB10, aarch64, sm_121a).
# CUDA 13.5 matches the toolkit the Windows build uses (build.cmd). Image tag: nibbler-build:cuda13.5.1
#   docker build -t nibbler-build:cuda13.5.1 -f linux/Dockerfile linux
FROM nvidia/cuda:13.5.1-devel-ubuntu26.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ cmake ninja-build git ca-certificates curl libcurl4-openssl-dev libssl-dev \
        python3 python3-numpy procps xz-utils \
    && rm -rf /var/lib/apt/lists/*
# FFmpeg 8.1, the version the repo's media goldens were made with (AGENTS.md: ffmpeg-8.1); Ubuntu's 8.0.1 decodes the
# test clip differently in the last bits. Nibbler runs ffmpeg/ffprobe from PATH, never linked.
RUN mkdir -p /opt/ffmpeg && curl -sfL https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linuxarm64-gpl-8.1.tar.xz \
        | tar xJ -C /opt/ffmpeg --strip-components=1 && /opt/ffmpeg/bin/ffmpeg -version | head -1
ENV PATH=/opt/ffmpeg/bin:$PATH
WORKDIR /work
