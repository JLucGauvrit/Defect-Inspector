# syntax=docker/dockerfile:1.7
# Interface Gradio : pas de torch, pas de GPU. Contexte de build : frontend/

# Même base que l'api (Debian 13 trixie slim + CPython 3.11), épinglée par digest : couches partagées
# sur la VM. Digest à rafraîchir avec `docker scout recommendations`.
ARG BASE_IMAGE=python:3.11-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

############################ base ############################
FROM ${BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    INSPECTOR_API_URL=http://backend:8000
# apt-get upgrade : correctifs de sécurité Debian publiés depuis l'image épinglée (openssl, glibc...).
# setuptools et wheel du Python système portent des CVE hautes (wheel, jaraco.context vendu par
# setuptools) et ne servent pas à l'exécution : retirés.
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/* \
    && pip uninstall -y setuptools wheel
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)" || exit 1

############################ dev ############################
FROM base AS dev
COPY requirements-dev.txt /tmp/requirements-dev.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements-dev.txt
WORKDIR /workspace
ENV PYTHONPATH=/workspace
# Code copié dans l'image, puis tenu à jour par `docker compose up --watch` (voir docker-compose.yaml)
COPY . .
CMD ["gradio", "dev.py", "--demo-name", "demo"]

############################ prod ############################
FROM base AS prod
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin inspector
WORKDIR /app
ENV PYTHONPATH=/app \
    HOME=/tmp \
    GRADIO_TEMP_DIR=/tmp/gradio
COPY --chown=inspector:inspector app ./app
USER inspector
CMD ["python", "-m", "app.app"]
