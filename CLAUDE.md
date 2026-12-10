# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commandes

- `docker compose up --build --watch` (ou `make dev`) : `backend` + `gradio` en local avec le GPU (`count: 1`), Compose Watch : toute modification dans `backend/` (ou `frontend/`) est copiée (`sync`) dans `/workspace` du conteneur, que `uvicorn --reload` (ou `gradio dev.py`) recharge à chaud ; `Dockerfile` et `requirements*.txt` déclenchent un rebuild. `docker-compose.yaml` n'est pas surveillé : relancer `up`. Sans `INSPECTOR_FAKE=1` devant, le registre est vide (pas encore de `inspector.detectors`) : l'UI démarre sans modèle. `make` n'est pas installé sur le poste Windows de dev.
- Poste de dev : Windows, Docker Desktop, une seule carte GeForce MX350 (Pascal sm_61, 2 Go, ~1,5 Go libres). torch 2.14.1+cu126 y tourne (le wheel embarque sm_60, compatible). Prod : une RTX 2060 SUPER (sm_75). Un modèle qui tient en prod peut manquer de VRAM en dev.
- `make test` : pytest des deux services ; un seul test : `docker compose run --rm --build --no-deps -e INSPECTOR_FAKE=1 backend pytest tests/test_core.py::test_cycle_rejected`
- Hors Docker : `cd backend && pytest` (config dans `backend/pyproject.toml`), `cd frontend && pytest`. Le back se teste sans torch.
- Données : `cd backend && python scripts/prepare_data.py --categories metal_nut screw carpet` (ou `docker compose run --rm --build prepare-data ...`, `make data`). Écrit `data/mvtec/<cat>/` (racine du dépôt, `INSPECTOR_DATA_DIR`), `backend/configs/splits/<cat>.json` et `frontend/app/examples/<cat>/`.
- `make prod-up | prod-logs | prod-down | gpu-check` (fichier `docker-compose.prod.yaml`)
- CI : `.github/workflows/tests.yml`, tests back et front (ubuntu-latest, `INSPECTOR_FAKE=1`) à chaque push sur `dev` (fusions comprises) et pour chaque pull request vers `dev`.
- CD : `.github/workflows/deploy.yml`, à chaque push sur `main` : `tests.yml` (appelé via `workflow_call`) puis `make prod-up` sur le runner auto-hébergé `[self-hosted, linux]`, attente que `defect-inspector-api` et `defect-inspector-ui` soient sains, `gpu-check`. `MEM_LIMIT` vient de la variable Actions facultative (6g par défaut).

## Architecture

- Deux services. `api` (`backend/`) : FastAPI, CUDA 12.6 + torch 2.14.1+cu126 via uv, GPU. `ui` (`frontend/`) : Gradio sur python:3.11-slim, sans torch ni GPU.
- `backend/src/inspector/core/` : `Result`, registre (`get`, `available`, `register`), détecteurs factices (`fake.py`).
- `backend/src/inspector/pipeline/graph.py` : schéma JSON v1 du pipeline, `infer` (charge, prédit, décharge), `run`.
- `backend/src/inspector/data/mvtec.py` : MVTec AD depuis l'export FiftyOne `Voxel51/mvtec-ad` (`samples.json`, pas `datasets.load_dataset()` qui perd les labels). Test coupé en `val` / `holdout` (graine fixe, stratifié par défaut) ; un découpage commité est relu, jamais refait sans `--resplit`. `holdout` n'est vu par aucun modèle.
- `backend/src/inspector/api/` : routes (`app.py`) et schémas JSON (`schemas.py`). Un verrou sérialise les inférences (un seul GPU). `bootstrap.py` remplit le registre au démarrage, `benchmark.py` lit `backend/results/benchmark.json`.
- `frontend/app/client.py` : seul lien UI -> API (`INSPECTOR_API_URL`). Le front n'importe jamais `inspector`. `app/app.py` assemble ; un fichier par onglet dans `app/tabs/` ; `app/common.py` : rendu d'images et erreurs.
- Heatmap transmise en PNG 8 bits base64. L'onglet Pipeline construit le graphe, l'API le valide.
- `gradio app/app.py` ne marche pas (collision de nom `app`) : utiliser `frontend/dev.py`.
- Prod : seul `ui` publie un port (7860 sur la VM) ; `api` reste interne au réseau du projet.
- Périmètre : le projet s'arrête aux conteneurs. Reverse proxy, DNS et exposition hors de la VM ne font pas partie du dépôt.

## Pièges

- Dev sans bind mount du code : Compose ignore les règles `develop.watch` sur un chemin déjà monté. Le code est copié dans l'image dev (`COPY . .`) ; sans `--watch`, les modifications ne sont pas vues. `uvicorn --reload-dir /workspace/src` : une modification hors de `src/` (configs, results) est copiée mais ne redémarre pas l'API. `docker compose run` utilise le code de l'image : passer `--build`.
- `make prod-up` passe `--remove-orphans` : sans ça, l'ancien conteneur unique `defect-inspector` garde le port 7860 et `ui` ne démarre pas.
- Le registre est global au processus : `backend/tests/test_api.py` le vide avant de démarrer l'app (le lifespan réenregistre les factices). `test_api.py` importe l'aide `chain` depuis `test_core.py`.
- L'avertissement `StarletteDeprecationWarning` (httpx dans `TestClient`) vient de FastAPI, pas du code.
- FiftyOne renomme les fichiers (`003-93.png`, `003_mask-66.png`) : `parse_samples` retire le suffixe pour retrouver les noms MVTec. Sous Windows, antivirus ou indexeur verrouillent brièvement les fichiers neufs (WinError 32) : d'où les retries de `download` et `_replace`. Le Hub renvoie des 429 aux clients anonymes : `max_workers=4`.
- `gr.Examples` crée un événement `load_example` public par défaut : passer `api_visibility="private"` (sinon `test_no_public_api` échoue).
- La sortie de `graph.run` part en JSON : convertir les valeurs numpy en types Python (`float`, `bool`).
- Gortex suit le dépôt : préfixer les chemins par `Defect-Inspector/` (plusieurs dépôts suivis ont un `README.md`). Il signale à tort `_lifespan` comme code mort et les routes comme sans consommateur (appels httpx de `client.py` non reliés).

## Documentation

Générée par Doxygen depuis `backend/src/inspector/` et `frontend/app/`, page d'accueil `docs/mainpage.md` (voir `Doxyfile`).

- En local : `doxygen Doxyfile`, puis ouvrir `docs/html/index.html` (`docs/html/` est ignoré par git). Graphviz (`dot`)
  est nécessaire pour les diagrammes de classes.
- CI : `.github/workflows/docs.yml` génère et déploie sur GitHub Pages à chaque push sur `main` touchant `backend/src/`,
  `frontend/app/`, `docs/`, `Doxyfile` ou le workflow ; lancement manuel possible. Les avertissements Doxygen apparaissent
  en annotation `::warning::` sans faire échouer le job. Le dépôt doit avoir Settings > Pages > Source = "GitHub Actions".
- `HIDE_UNDOC_MEMBERS = YES` : une fonction, classe ou module sans docstring n'apparaît pas. Documenter tout nouvel
  élément public et vérifier les avertissements du workflow.
- Style : une docstring `"""..."""` simple est affichée telle quelle. Pour une doc formatée, commencer par `"""!` et
  utiliser `@param`, `@return`, `@throws`. Documenter les attributs avec un commentaire `##` sur la ligne au-dessus.
- En ajoutant un module ou en changeant l'architecture, mettre à jour `docs/mainpage.md` en même temps que ce fichier.
