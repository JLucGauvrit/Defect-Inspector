# Images bouchons pour tests/compose/check_prod.sh : mêmes rôles que les vraies images de prod
# (même commande pour weights-sync, mêmes ports et healthchecks), en quelques Mo et sans GPU.

############################ prod : remplace l'image api ############################
FROM python:3.11-slim AS prod
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src
WORKDIR /app
# `python -m inspector.hub sync` (commande de weights-sync) : sort en 0 comme le vrai sync.
# /health : fichier servi par http.server, pour le healthcheck.
RUN mkdir -p src/inspector \
    && touch src/inspector/__init__.py \
    && printf 'import sys\nprint("bouchon inspector.hub", *sys.argv[1:])\n' > src/inspector/hub.py \
    && echo ok > health
EXPOSE 8000
HEALTHCHECK --interval=2s --timeout=2s --start-period=5s --retries=15 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1
CMD ["python", "-m", "http.server", "8000", "--directory", "/app"]

############################ ui : remplace l'image ui ############################
FROM python:3.11-slim AS ui
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN echo ok > index.html
EXPOSE 7860
HEALTHCHECK --interval=2s --timeout=2s --start-period=5s --retries=15 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=2)" || exit 1
CMD ["python", "-m", "http.server", "7860", "--directory", "/app"]
