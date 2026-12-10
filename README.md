# Defect Inspector

Détection de défauts industriels : 4 approches comparées sur MVTec AD.
Interface Gradio à 4 onglets : Inspection, Comparaison, Benchmark, Pipeline.

## Architecture

Deux conteneurs :

| Service | Dossier | Rôle |
|---|---|---|
| `api` | `backend/` | FastAPI + CUDA/torch, GPU. Registre des détecteurs, inférence, pipeline, benchmark. Port 8000, jamais publié en prod. |
| `ui` | `frontend/` | Gradio, sans torch ni GPU. Rendu (heatmap, masque, boîtes) ; tout passe par l'API (`app/client.py`). Port 7860. |

L'ui démarre une fois l'api saine. Les deux ne partagent aucun code : leur seul contrat est l'API HTTP
décrite plus bas.

```
backend/                   service api
  Dockerfile               CUDA 12.6 + torch 2.14.1+cu126, cibles dev / prod
  src/inspector/core/      Result, registre, détecteurs factices
  src/inspector/pipeline/  schéma de graphe v1 et exécuteur
  src/inspector/api/       routes FastAPI et schémas JSON
  src/inspector/data/      préparation de MVTec AD (format, découpage val / holdout)
  scripts/prepare_data.py  téléchargement et préparation des données
  configs/splits/          découpage val / holdout par catégorie (commité)
  results/                 benchmark.json
  tests/
frontend/                  service ui
  Dockerfile               python:3.11-slim, cibles dev / prod
  app/client.py            client HTTP de l'API
  app/examples/<cat>/      exemples de l'onglet Inspection (holdout MVTec AD)
  app/tabs/                un fichier par onglet
  tests/
docker-compose.yaml        dev
docker-compose.prod.yaml   prod
```

## Lancer en local (avec le GPU)

Prérequis : Docker avec accès au GPU NVIDIA (Docker Desktop + WSL2 sous Windows, NVIDIA Container
Toolkit sous Linux). L'api prend la carte de la machine (`count: 1`).

```bash
INSPECTOR_FAKE=1 docker compose up --build   # détecteurs factices : http://127.0.0.1:7860
docker compose up --build                    # détecteurs réels (registre vide tant que inspector.detectors n'existe pas)
make test                                    # tests des deux services (détecteurs factices)
```

La documentation interactive de l'API est sur http://127.0.0.1:8000/docs (dev seulement). Le rechargement
auto est actif des deux côtés (code monté en volume). Sous Windows sans `make`, `docker compose up --build`
suffit pour le dev.

Sans Docker, détecteurs factices :

```bash
cd backend  && pip install -r requirements.txt && INSPECTOR_FAKE=1 PYTHONPATH=src uvicorn inspector.api.app:app --port 8000
cd frontend && pip install -r requirements.txt && INSPECTOR_API_URL=http://127.0.0.1:8000 python -m app.app
```

Tests sans Docker ni torch : `pip install -r requirements.txt -r requirements-dev.txt`, puis `pytest`
dans `backend/` et dans `frontend/`.

## Données

MVTec AD vient du dépôt Hugging Face [Voxel51/mvtec-ad](https://huggingface.co/datasets/Voxel51/mvtec-ad),
un export FiftyOne (lu via `samples.json` : ni FiftyOne, ni MongoDB, ni `datasets.load_dataset()`).

```bash
cd backend && python scripts/prepare_data.py --categories metal_nut screw carpet
docker compose run --rm --build prepare-data --categories metal_nut screw carpet   # ou dans Docker
```

Le script télécharge uniquement les images et masques des catégories demandées, puis :

- les range au format MVTec standard, lu directement par le datamodule MVTec d'Anomalib :
  `<DATA_DIR>/mvtec/<cat>/train/good/`, `test/<défaut>/`, `ground_truth/<défaut>/<nom>_mask.png`
  (masques binarisés 0 / 255) ;
- coupe le test en deux, stratifié par type de défaut, graine fixe : `val` (réglage des seuils,
  images de défauts pour l'entraînement de YOLO) et `holdout` (benchmark final, jamais vu par
  aucun modèle). Le découpage est écrit dans `backend/configs/splits/<cat>.json` (commité) : un
  découpage existant est relu, jamais refait sans `--resplit` ;
- affiche le nombre d'images par split et par type de défaut ;
- copie 2 images saines et 3 défectueuses du holdout dans `frontend/app/examples/<cat>/`.

Il est idempotent : une image déjà en place n'est pas retéléchargée. `DATA_DIR` vient de
`INSPECTOR_DATA_DIR` (par défaut `data/` à la racine du dépôt, ignoré par git). En dev, `./data` est
monté dans le conteneur `backend` sur `/data/datasets`. Le train ne contient que des images saines.

### Attribution

MVTec AD : Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger, « A Comprehensive
Real-World Dataset for Unsupervised Anomaly Detection », CVPR 2019. © 2019 MVTec Software GmbH.
Sous licence [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) : **usage non
commercial uniquement**. Les images de `frontend/app/examples/` en sont extraites et restent sous
cette licence. La licence et le readme d'origine sont copiés dans `<DATA_DIR>/mvtec/`.

## Prod (VM du homelab)

```bash
make prod-up      # build + démarrage, retire les conteneurs orphelins (dont l'ancien conteneur unique)
make prod-logs
make gpu-check    # l'api doit voir une seule carte
make prod-down
```

L'UI écoute sur le port 7860 de la VM. Son exposition au-delà de la VM ne relève pas de ce dépôt.
`MEM_LIMIT` (6g par défaut) limite la mémoire de l'api.

### Intégration et déploiement continus

`.github/workflows/tests.yml` : à chaque push sur `dev` (fusions comprises) et pour chaque pull request
vers `dev`, les tests des deux services tournent sur un runner GitHub, sans déploiement.

`.github/workflows/deploy.yml` : à chaque push sur `main`, les mêmes tests (`tests.yml`) tournent sur un
runner GitHub, puis le runner auto-hébergé du homelab lance `make prod-up`, attend que `api` et `ui`
soient sains et vérifie que l'api voit exactement une carte. Lancement manuel possible (onglet Actions).

Prérequis sur le dépôt : aucun (variable Actions `MEM_LIMIT` seulement si autre que 6g).
Prérequis sur l'hôte du runner : Docker + compose v2, make, NVIDIA Container Toolkit,
utilisateur du runner autorisé à lancer docker.

## API

| Route | Entrée | Sortie |
|---|---|---|
| `GET /health` | | `{"status", "models"}` |
| `GET /models` | | `[{"name", "family", "needs_defect_images"}]` |
| `POST /infer` | multipart : `image`, `model`, `category` | `{"score", "is_defect", "heatmap_png", "boxes", "latency_ms", "model_name"}` |
| `POST /pipeline/run` | multipart : `image`, `category`, `graph` (JSON) | `{"steps", "is_defect", "score", "result", "output_mode"}` |
| `GET /benchmark` | | `{"rows", "message"}` |

`heatmap_png` : PNG 8 bits en base64 (0 = 0.0, 255 = 1.0). `boxes` : `[x1, y1, x2, y2, confiance]` en pixels
de l'image envoyée. Erreurs : `{"detail": "..."}`, 404 modèle inconnu, 422 image ou graphe invalide.
Les inférences passent une par une (un seul GPU).

## Contrat d'un détecteur

Un détecteur enregistré expose `name`, `family`, `needs_defect_images`,
`load()`, `unload()` et `predict(image, category) -> Result`.
Le score est normalisé dans [0, 1] ; la heatmap est HxW dans [0, 1].
Les détecteurs réels sont chargés depuis `inspector.detectors` (s'il existe, dans `backend/src/`).

## Format de backend/results/benchmark.json

Lu tel quel par l'API et affiché par l'onglet Benchmark, jamais recalculé. Champs absents ou `null` : cellule vide.

```json
{"rows": [{"model": "...", "family": "...", "dataset": "...", "hardware": "cpu",
           "auroc_image": null, "auroc_pixel": null, "f1": null, "latency_ms": null,
           "needs_defect_images": null, "per_category": {"bottle": null}}]}
```

## Pipeline

L'onglet construit un graphe au schéma v1 de `backend/src/inspector/pipeline/graph.py` ; l'API le valide
et l'exécute. `gradio_workflowbuilder` 0.0.1 exige gradio<6 et propose des nœuds orientés agents LLM :
l'onglet utilise donc la liste d'étapes configurables.
