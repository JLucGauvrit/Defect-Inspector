# syntax=docker/dockerfile:1.7
# API d'inférence (FastAPI) : CUDA, torch, détecteurs. Contexte de build : backend/

# --- Image de base : Debian 13 (trixie) slim + CPython 3.11 officiel, épinglée par digest ---
# Pas d'image nvidia/cuda : le wheel torch cu126 installe lui-même CUDA 12.6 et cuDNN 9 (paquets
# nvidia-*-cu12 du venv, chargés par torch). Les bibliothèques de nvidia/cuda:*-cudnn-runtime
# (cuDNN, cuBLAS, NPP : ~3 Go) faisaient doublon et n'étaient pas utilisées. Seul le pilote (libcuda,
# nvidia-smi) vient de l'hôte : le NVIDIA Container Toolkit (ou Docker Desktop sous WSL2) le monte
# quelle que soit la distribution, selon les variables NVIDIA_* ci-dessous.
# Digest à rafraîchir avec `docker scout recommendations` (même tag, image reconstruite).
ARG BASE_IMAGE=python:3.11-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
ARG UV_VERSION=0.13.13

# --- Versions vérifiées sur download.pytorch.org (index cu126, cp311 manylinux x86_64) ---
# torch 2.14.1 est la dernière version publiée en cu126 : torch 2.15 ne sort plus de wheel
# CUDA 12.x (cu132 uniquement). cu126 inclut sm_60/61 (Pascal, MX350 de dev) et sm_75 (Turing,
# RTX 2060 SUPER).
ARG TORCH_VERSION=2.14.1
ARG TORCHVISION_VERSION=0.29.1
ARG TORCH_CUDA=cu126

############################ base ############################
FROM ${BASE_IMAGE} AS base
ARG UV_VERSION
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCH_CUDA

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    HF_HOME=/data/hf \
    TORCH_HOME=/data/hf/torch \
    INSPECTOR_WEIGHTS_DIR=/data/weights \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib
# NVIDIA_* : mêmes valeurs que les images nvidia/cuda (pilote compute + nvidia-smi pour `make gpu-check`).
# Caches des backbones (HF_HOME, TORCH_HOME) dans le volume hf-cache : la prod est en read_only, sans
# eux les poids pré-entraînés seraient retéléchargés dans /tmp à chaque démarrage. Ultralytics et
# matplotlib écrivent leur configuration dans /tmp (tmpfs en prod).

# Paquets système, en une couche :
# - apt-get upgrade : correctifs de sécurité Debian publiés depuis l'image épinglée (openssl, glibc...) ;
# - libgl1, libglib2.0-0t64 : ultralytics installe opencv-python (build Qt, pas headless), dont
#   cv2 charge libGL.so.1 et libgthread-2.0.so.0 ;
# - setuptools et wheel du Python système (inutiles : le venv a les siens s'il en faut) portent des CVE
#   hautes (wheel, jaraco.context vendu par setuptools) : retirés ;
# - uv via PyPI (version vérifiée) : évite de dépendre de ghcr.io.
# Les bibliothèques de compatibilité ascendante d'une image CUDA (cuda*/compat) masquent celles du
# pilote hôte quand il est plus récent : torch.cuda.is_available() renvoie alors False. Cette base
# n'en a pas ; le `rm` reste en garde-fou si BASE_IMAGE redevient une image nvidia/cuda.
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /usr/local/cuda*/compat && ldconfig \
    && pip install --no-cache-dir --disable-pip-version-check "uv==${UV_VERSION}" \
    && pip uninstall -y --disable-pip-version-check setuptools wheel \
    && uv venv /opt/venv --python /usr/local/bin/python3.11

# Torch d'abord (wheel CUDA épinglé), puis le reste
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
      --extra-index-url https://download.pytorch.org/whl/${TORCH_CUDA} \
      "torch==${TORCH_VERSION}+${TORCH_CUDA}" "torchvision==${TORCHVISION_VERSION}+${TORCH_CUDA}"

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r /tmp/requirements.txt

# Détecteurs réels (anomalib, ultralytics, transformers), après torch : torch et torchvision sont
# passés en contrainte pour qu'aucune dépendance ne remplace le wheel CUDA.
COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    printf 'torch==%s+%s\ntorchvision==%s+%s\n' \
      "${TORCH_VERSION}" "${TORCH_CUDA}" "${TORCHVISION_VERSION}" "${TORCH_CUDA}" > /tmp/torch-constraints.txt \
    && uv pip install \
      --extra-index-url https://download.pytorch.org/whl/${TORCH_CUDA} --index-strategy unsafe-best-match \
      -c /tmp/torch-constraints.txt -r /tmp/requirements-ml.txt \
    && python -c "import torch; v = torch.__version__; assert v.endswith('+${TORCH_CUDA}'), v; print('torch', v)"

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

############################ dev ############################
FROM base AS dev
COPY requirements-dev.txt /tmp/requirements-dev.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r /tmp/requirements-dev.txt
WORKDIR /workspace
ENV PYTHONPATH=/workspace/src
# Code copié dans l'image, puis tenu à jour par `docker compose up --watch` (voir docker-compose.yaml)
COPY . .
CMD ["uvicorn", "inspector.api.app:app", "--host", "0.0.0.0", "--port", "8000", \
     "--reload", "--reload-dir", "/workspace/src"]

############################ prod ############################
FROM base AS prod
RUN useradd --uid 10001 --create-home --home-dir /home/inspector --shell /usr/sbin/nologin inspector \
    && mkdir -p /data/weights /data/hf \
    && chown -R inspector:inspector /data
WORKDIR /app
ENV PYTHONPATH=/app/src \
    HOME=/tmp
COPY --chown=inspector:inspector src ./src
COPY --chown=inspector:inspector configs ./configs
COPY --chown=inspector:inspector results ./results
USER inspector
CMD ["uvicorn", "inspector.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
