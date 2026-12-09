# syntax=docker/dockerfile:1.7

# --- Versions vérifiées sur download.pytorch.org (index cu126, cp311 manylinux x86_64) ---
# torch 2.14.1 est la dernière version publiée en cu126 : torch 2.15 ne sort plus de wheel
# CUDA 12.x (cu132 uniquement). cu126 inclut sm_75 (Turing, RTX 2060 SUPER).
ARG CUDA_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
ARG TORCH_VERSION=2.14.1
ARG TORCHVISION_VERSION=0.29.1
ARG TORCH_CUDA=cu126

############################ base ############################
FROM ${CUDA_IMAGE} AS base
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCH_CUDA

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgl1 libglib2.0-0 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# uv via PyPI (version vérifiée) : évite de dépendre de ghcr.io
RUN pip3 install --no-cache-dir uv==0.13.13

# Python 3.11 géré par uv (Ubuntu 22.04 fournit 3.10)
RUN uv venv /opt/venv --python 3.11

# Torch d'abord (wheel CUDA épinglé), puis le reste
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
      --extra-index-url https://download.pytorch.org/whl/${TORCH_CUDA} \
      "torch==${TORCH_VERSION}+${TORCH_CUDA}" "torchvision==${TORCHVISION_VERSION}+${TORCH_CUDA}"

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r /tmp/requirements.txt

############################ dev ############################
FROM base AS dev
COPY requirements-dev.txt /tmp/requirements-dev.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r /tmp/requirements-dev.txt
WORKDIR /workspace
ENV PYTHONPATH=/workspace:/workspace/src
EXPOSE 7860
# Le code est monté en volume (voir compose.dev.yml)
CMD ["gradio", "dev.py", "--demo-name", "demo"]

############################ prod ############################
FROM base AS prod
RUN useradd --uid 10001 --create-home --home-dir /home/inspector --shell /usr/sbin/nologin inspector \
    && mkdir -p /data/weights /data/hf \
    && chown -R inspector:inspector /data
WORKDIR /app
ENV PYTHONPATH=/app:/app/src \
    HOME=/tmp \
    HF_HOME=/data/hf \
    GRADIO_TEMP_DIR=/tmp/gradio \
    INSPECTOR_WEIGHTS_DIR=/data/weights
COPY --chown=inspector:inspector src ./src
COPY --chown=inspector:inspector app ./app
COPY --chown=inspector:inspector results ./results
USER inspector
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)" || exit 1
CMD ["python", "-m", "app.app"]
