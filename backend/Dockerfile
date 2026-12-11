# syntax=docker/dockerfile:1.7
# API d'inférence (FastAPI) : CUDA, torch, détecteurs. Contexte de build : backend/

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
    HF_HOME=/data/hf \
    TORCH_HOME=/data/hf/torch \
    INSPECTOR_WEIGHTS_DIR=/data/weights \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib
# Caches des backbones (HF_HOME, TORCH_HOME) dans le volume hf-cache : la prod est en read_only, sans
# eux les poids pré-entraînés seraient retéléchargés dans /tmp à chaque démarrage. Ultralytics et
# matplotlib écrivent leur configuration dans /tmp (tmpfs en prod).

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgl1 libglib2.0-0 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Les bibliothèques de compatibilité ascendante de l'image (cuda*/compat) masquent celles du
# pilote hôte quand il est plus récent : torch.cuda.is_available() renvoie alors False. Les retirer
# laisse le pilote monté par le NVIDIA Container Toolkit. En base (root) : vaut pour dev et prod.
RUN rm -rf /usr/local/cuda*/compat && ldconfig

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
