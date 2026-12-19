# syntax=docker/dockerfile:1
#
# Container image for Stralith: the engine, the Python server and its venv on an
# NVIDIA CUDA 13 runtime.
#
# Build from the repository root:
#   docker build -t stralith .
#
# The host needs an NVIDIA Blackwell GPU (compute capability 12.0) and a driver
# of the R580 branch or newer. The GPU reaches the container through the NVIDIA
# container runtime. Building needs no GPU: the engine is compiled for sm_120
# with no device present, and nothing runs CUDA during the build.
#
# The tree inside the image is a release archive's, with the venv already
# installed: bin/, serve/, tools/, data/ and .venv/ under one top directory. A
# binary finds its install root as the directory above itself, and reads the
# expert profiles from <install root>/data/profiles, execs the python of
# <install root>/.venv for `stralith serve` and looks for the stralith-vision
# sidecar beside itself. The top directory is the same fixed path in both stages
# because the venv's own scripts name it absolutely.
#
# Mounts:
#   /data    stralith_config.json (v2; tools/migrations/config_v1_to_v2.py converts
#            an older file) and, since HOME is pinned there, the server's folder
#            per model under ~/.cache/stralith: its engine log and, when the
#            conversation disk tier is on, that tier
#   /models  the .basalt model files

ARG CUDA_TAG=13.4.3

# ------------------------------------------------------------------ build stage
FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS builder

# Models built into the image (cmake -DSTRALITH_MODELS): "all" builds every model; a semicolon list of
# architecture ids from STRALITH_BUILTIN_MODELS (see cmake/models.cmake) builds only those, for hosts that serve a subset.
ARG STRALITH_MODELS=all

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates cmake git python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/stralith
COPY . /opt/stralith/

# The build makes .venv with uv (cmake/python_env.cmake) on the image's /usr/bin/python3, which the final stage has at the
# same path: never on a Python uv would download into the builder's home, which the final stage does not copy.
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRALITH_MODELS="${STRALITH_MODELS}" \
    && UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never \
       cmake --build build -j"$(nproc)"

# ----------------------------------------------------------------- final stage
FROM nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04

# The base already carries cuBLAS, the one CUDA library the engine loads (the
# CUDA runtime is linked into it). python3 is what the venv's python points at;
# the FFmpeg libraries are loaded at run time for video input.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libavcodec60 libavformat60 libavutil58 libswscale7 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/stralith

# The runtime tree: the binaries, the server and the tools it imports, the data/
# the engine reads, the venv, and the licences.
COPY --from=builder /opt/stralith/.venv            /opt/stralith/.venv
COPY --from=builder /opt/stralith/bin              /opt/stralith/bin
COPY --from=builder /opt/stralith/serve            /opt/stralith/serve
COPY --from=builder /opt/stralith/tools            /opt/stralith/tools
COPY --from=builder /opt/stralith/data             /opt/stralith/data
COPY --from=builder /opt/stralith/pyproject.toml \
                  /opt/stralith/uv.lock \
                  /opt/stralith/
COPY --from=builder /opt/stralith/LICENSE \
                  /opt/stralith/THIRD_PARTY_LICENSES \
                  /opt/stralith/

ENV HOME=/data \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/stralith/bin:$PATH

# Serve the config from the /data mount, bound to 0.0.0.0 so a mapped port
# reaches the server (loopback is the built-in default). Arguments given after
# the image name follow the entrypoint, e.g. --api-key KEY. The served port is
# server.port (8080) and the host mapping has to match it.
EXPOSE 8080

ENTRYPOINT ["stralith", "serve", "--config", "/data/stralith_config.json", "--host", "0.0.0.0"]
