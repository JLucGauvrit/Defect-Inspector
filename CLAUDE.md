# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commandes

- `make dev` : UI en conteneur, CPU + `INSPECTOR_FAKE=1`, rechargement auto (`gradio dev.py --demo-name demo`)
- `make dev-gpu` : idem avec la vraie carte (`GPU_UUID` dans `.env`)
- `make test` : pytest dans le conteneur dev ; un seul test : `docker compose -f compose.dev.yml run --rm inspector pytest tests/test_core.py::test_cycle_rejected`
- `make prod-up | prod-logs | prod-down | prod-gpu-check`
- Hors Docker : `INSPECTOR_FAKE=1 PYTHONPATH=.:src python -m app.app` (port 7860)

## Architecture

- `src/inspector/core/` : `Result`, registre (`get`, `available`, `register`), détecteurs factices (`fake.py`).
- `src/inspector/pipeline/graph.py` : schéma JSON du pipeline, `infer` (charge, prédit, décharge), `run`.
- `app/app.py` assemble ; un fichier par onglet dans `app/tabs/` ; `app/common.py` : rendu d'images et erreurs.
- L'UI ne passe que par le registre et `Result`. `gradio app/app.py` ne marche pas (collision de nom `app`) : utiliser `dev.py`.
- Docker : stages `base` (CUDA 12.6 + torch 2.14.1+cu126 via uv), `dev`, `prod`. Prod sans port publié, réseau externe `caddy`.
