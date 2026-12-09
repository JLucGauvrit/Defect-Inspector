# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commandes

- `make dev` : UI en conteneur, CPU + `INSPECTOR_FAKE=1`, rechargement auto (`gradio dev.py --demo-name demo`)
- `make dev-gpu` : idem avec la vraie carte (`GPU_UUID` dans `.env`)
- `make test` : pytest dans le conteneur dev ; un seul test : `docker compose -f compose.dev.yml run --rm inspector pytest tests/test_core.py::test_cycle_rejected`
- `make prod-up | prod-logs | prod-down | prod-gpu-check`
- CD : `.github/workflows/deploy.yml`, à chaque push sur `main` : tests (ubuntu-latest) puis `make prod-up` sur le runner auto-hébergé `[self-hosted, linux]`. Pas de `.env` : la prod prend la seule carte de la VM (`count: 1`), `MEM_LIMIT` vient de la variable Actions facultative (6g par défaut).
- Hors Docker : `INSPECTOR_FAKE=1 PYTHONPATH=.:src python -m app.app` (port 7860)

## Architecture

- `src/inspector/core/` : `Result`, registre (`get`, `available`, `register`), détecteurs factices (`fake.py`).
- `src/inspector/pipeline/graph.py` : schéma JSON du pipeline, `infer` (charge, prédit, décharge), `run`.
- `app/app.py` assemble ; un fichier par onglet dans `app/tabs/` ; `app/common.py` : rendu d'images et erreurs.
- L'UI ne passe que par le registre et `Result`. `gradio app/app.py` ne marche pas (collision de nom `app`) : utiliser `dev.py`.
- Docker : stages `base` (CUDA 12.6 + torch 2.14.1+cu126 via uv), `dev`, `prod`. Prod : port 7860 publié sur la VM.
- Périmètre : le projet s'arrête au conteneur. Reverse proxy, DNS et exposition hors de la VM ne font pas partie du dépôt.

## Documentation

Générée par Doxygen depuis `src/inspector/` et `app/`, page d'accueil `docs/mainpage.md` (voir `Doxyfile`).

- En local : `doxygen Doxyfile`, puis ouvrir `docs/html/index.html` (`docs/html/` est ignoré par git). Graphviz (`dot`)
  est nécessaire pour les diagrammes de classes.
- CI : `.github/workflows/docs.yml` génère et déploie sur GitHub Pages à chaque push sur `main` touchant `src/`, `app/`,
  `docs/`, `Doxyfile` ou le workflow ; lancement manuel possible. Les avertissements Doxygen apparaissent en annotation
  `::warning::` sans faire échouer le job. Le dépôt doit avoir Settings > Pages > Source = "GitHub Actions".
- `HIDE_UNDOC_MEMBERS = YES` : une fonction, classe ou module sans docstring n'apparaît pas. Documenter tout nouvel
  élément public et vérifier les avertissements du workflow.
- Style : une docstring `"""..."""` simple est affichée telle quelle. Pour une doc formatée, commencer par `"""!` et
  utiliser `@param`, `@return`, `@throws`. Documenter les attributs avec un commentaire `##` sur la ligne au-dessus.
- En ajoutant un module ou en changeant l'architecture, mettre à jour `docs/mainpage.md` en même temps que ce fichier.
