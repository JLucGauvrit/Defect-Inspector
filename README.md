<div align="center">

# Defect Inspector

**Détection de défauts industriels par vision : quatre familles d'approches comparées sur MVTec AD.**

[![CI](https://github.com/JLucGauvrit/Defect-Inspector/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/JLucGauvrit/Defect-Inspector/actions/workflows/ci.yml)
[![Déploiement](https://github.com/JLucGauvrit/Defect-Inspector/actions/workflows/deploy.yml/badge.svg?branch=main)](https://github.com/JLucGauvrit/Defect-Inspector/actions/workflows/deploy.yml)
[![Documentation](https://github.com/JLucGauvrit/Defect-Inspector/actions/workflows/docs.yml/badge.svg?branch=main)](https://docs-defect-inspector.gvrt.fr/namespaces.html)
[![Licence : MIT](https://img.shields.io/badge/licence-MIT-yellow.svg)](LICENSE)

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA 12.6](https://img.shields.io/badge/CUDA-12.6-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio 6](https://img.shields.io/badge/Gradio-6-F97316?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![Dataset : MVTec AD](https://img.shields.io/badge/dataset-MVTec%20AD%20(CC%20BY--NC--SA%204.0)-lightgrey)](https://www.mvtec.com/company/research/datasets/mvtec-ad)

[Fonctionnalités](#fonctionnalités) ·
[Démarrage rapide](#démarrage-rapide) ·
[Architecture](#architecture) ·
[API](#api) ·
[Déploiement](#déploiement) ·
[Documentation](https://docs-defect-inspector.gvrt.fr/namespaces.html)

</div>

---

## Sommaire

- [Présentation](#présentation)
- [Fonctionnalités](#fonctionnalités)
- [Stack technique](#stack-technique)
- [Architecture](#architecture)
- [Démarrage rapide](#démarrage-rapide)
- [Données](#données)
- [API](#api)
- [Étendre : ajouter un détecteur](#étendre--ajouter-un-détecteur)
- [Tests et qualité](#tests-et-qualité)
- [Déploiement](#déploiement)
- [Documentation](#documentation)
- [Contribuer](#contribuer)
- [Licence et attribution](#licence-et-attribution)

## Présentation

Defect Inspector compare plusieurs approches de détection d'anomalies visuelles sur le jeu de données
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) et les rend utilisables depuis une
interface web. Il compare quatre familles de modèles :

| Famille | Images de défauts à l'entraînement | Sortie |
|---|:---:|---|
| Statistique | non | score + heatmap |
| Banque de mémoire | non | score + heatmap |
| Reconstruction | non | score + heatmap |
| Détection supervisée | oui | score + heatmap + boîtes |

Chaque détecteur respecte le même contrat. On peut donc les interroger seuls, les comparer sur une même
image ou les chaîner dans un pipeline.

> **État du projet :** l'infrastructure (API, UI, données, CI/CD, documentation) est en place. Les
> détecteurs réels (`inspector.detectors`) sont en cours de développement. En attendant, des détecteurs
> factices (`INSPECTOR_FAKE=1`) permettent de faire tourner toute la chaîne.

## Fonctionnalités

L'interface Gradio a quatre onglets :

- **Inspection** : envoi d'une image, score d'anomalie, décision défaut / conforme, heatmap, masque et
  boîtes englobantes. Des exemples tirés du holdout sont fournis pour chaque catégorie.
- **Comparaison** : tous les modèles sur la même image, côte à côte, avec leur latence.
- **Benchmark** : AUROC image et pixel, F1 et latence par modèle et par catégorie, lus depuis
  `backend/results/benchmark.json`.
- **Pipeline** : construction d'une chaîne d'étapes configurables. L'API la valide puis l'exécute.

Côté plateforme :

- une API d'inférence GPU avec un registre de détecteurs chargés au premier usage puis gardés en
  mémoire (LRU borné par `INSPECTOR_MAX_LOADED`), et des inférences sérialisées (un seul GPU) ;
- une préparation des données reproductible : découpage `val` / `holdout` stratifié, graine fixe,
  découpage commité ; le `holdout` n'est vu par aucun modèle ;
- un environnement de dev conteneurisé avec rechargement à chaud (Compose Watch) ;
- CI à chaque push et pull request, CD vers un runner auto-hébergé GPU, documentation Doxygen publiée
  sur GitHub Pages.

## Stack technique

| Domaine | Outils |
|---|---|
| Inférence | PyTorch 2.14.1 (CUDA 12.6), NumPy, Pillow |
| API | FastAPI, Uvicorn, python-multipart |
| Interface | Gradio 6, httpx, pandas |
| Données | Hugging Face Hub (`Voxel51/mvtec-ad`) |
| Conteneurs | Docker, Docker Compose (Watch), NVIDIA Container Toolkit |
| CI/CD | GitHub Actions (runners hébergés + runner auto-hébergé GPU) |
| Documentation | Doxygen, Graphviz, GitHub Pages |
| Tests | pytest |

## Architecture

```
┌──────────────────────┐   HTTP (JSON, multipart)   ┌──────────────────────────────┐
│ ui : Gradio          │ ─────────────────────────▶ │ api : FastAPI + PyTorch      │
│ python:3.11-slim     │                            │ CUDA 12.6, GPU               │
│ sans torch ni GPU    │ ◀───────────────────────── │ registre · pipeline · bench  │
│ port 7860 (publié)   │   score, heatmap PNG, …    │ port 8000 (interne)          │
└──────────────────────┘                            └──────────────────────────────┘
```

| Service | Dossier | Rôle |
|---|---|---|
| `api` | `backend/` | FastAPI + CUDA/torch, GPU. Registre des détecteurs, inférence, pipeline, benchmark. Port 8000, jamais publié en prod. |
| `ui` | `frontend/` | Gradio, sans torch ni GPU. Rendu (heatmap, masque, boîtes) ; tout passe par l'API (`app/client.py`). Port 7860. |

L'`ui` démarre une fois l'`api` saine. Les deux services ne partagent aucun code : leur seul contrat est
l'[API HTTP](#api).

```
backend/                   service api
  Dockerfile               python:3.11-slim + torch 2.14.1+cu126 (CUDA 12.6), cibles dev / prod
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
  dev.py                   point d'entrée du rechargement à chaud
  tests/
docs/                      page d'accueil Doxygen
docker-compose.yaml        dev
docker-compose.prod.yaml   prod
Makefile                   raccourcis dev / prod
```

## Démarrage rapide

### Prérequis

- Docker avec Compose v2 et accès au GPU NVIDIA : Docker Desktop + WSL2 sous Windows, NVIDIA Container
  Toolkit sous Linux. L'`api` prend une carte de la machine (`count: 1`).
- Facultatif : `make` (les commandes `docker compose` équivalentes sont données ci-dessous).

### Avec Docker (recommandé)

```bash
git clone https://github.com/JLucGauvrit/Defect-Inspector.git
cd Defect-Inspector

# Détecteurs factices : aucune donnée ni aucun poids nécessaire
INSPECTOR_FAKE=1 docker compose up --build --watch
```

| URL | Contenu |
|---|---|
| http://127.0.0.1:7860 | interface Gradio |
| http://127.0.0.1:8000/docs | documentation interactive de l'API (dev uniquement) |

Avec `--watch`, toute modification dans `backend/` ou `frontend/` est copiée dans le conteneur et rechargée
à chaud. Un changement de `Dockerfile` ou de `requirements*.txt` déclenche un rebuild. Sans
`INSPECTOR_FAKE=1`, le registre reste vide tant que `inspector.detectors` n'existe pas.

| `make` | Équivalent |
|---|---|
| `make dev` | `docker compose up --build --watch` |
| `make test` | tests des deux services, détecteurs factices |
| `make data` | préparation de MVTec AD (`metal_nut screw carpet` par défaut) |

### Sans Docker (détecteurs factices)

```bash
cd backend  && pip install -r requirements.txt && INSPECTOR_FAKE=1 PYTHONPATH=src uvicorn inspector.api.app:app --port 8000
cd frontend && pip install -r requirements.txt && INSPECTOR_API_URL=http://127.0.0.1:8000 python -m app.app
```

### Variables d'environnement

| Variable | Service | Rôle | Défaut |
|---|---|---|---|
| `INSPECTOR_FAKE` | api | `1` : enregistre les détecteurs factices | vide |
| `INSPECTOR_API_URL` | ui | URL de l'API | `http://127.0.0.1:8000` (`http://backend:8000` en dev Docker) |
| `INSPECTOR_DATA_DIR` | api, scripts | racine des données | `data/` à la racine du dépôt |
| `INSPECTOR_WEIGHTS_DIR` | api, scripts | racine des poids entraînés | `/data/weights` (Docker), `weights/` sinon |
| `INSPECTOR_WEIGHTS_REPO` | weights-sync, train | dépôt Hugging Face des poids | `Jihlrook/defect-inspector-weights` |
| `INSPECTOR_WEIGHTS_REVISION` | weights-sync | révision du dépôt des poids | `main` |
| `HF_TOKEN` | train | jeton Hugging Face en écriture, pour `make publish-weights` (`.env`) | vide |
| `MEM_LIMIT` | api, weights-sync (prod) | limite mémoire du conteneur | `6g` |

## Données

MVTec AD vient du dépôt Hugging Face [Voxel51/mvtec-ad](https://huggingface.co/datasets/Voxel51/mvtec-ad),
un export FiftyOne lu via `samples.json` (ni FiftyOne, ni MongoDB, ni `datasets.load_dataset()`).

```bash
cd backend && python scripts/prepare_data.py --categories metal_nut screw carpet
# ou dans Docker
docker compose run --rm --build prepare-data --categories metal_nut screw carpet
```

Le script télécharge uniquement les images et masques des catégories demandées, puis :

1. les range au format MVTec standard, lu directement par le datamodule MVTec d'Anomalib :
   `<DATA_DIR>/mvtec/<cat>/train/good/`, `test/<défaut>/`, `ground_truth/<défaut>/<nom>_mask.png`
   (masques binarisés 0 / 255) ;
2. coupe le test en deux, stratifié par type de défaut, avec une graine fixe :
   - `val` : réglage des seuils, images de défauts pour l'entraînement de YOLO ;
   - `holdout` : benchmark final, jamais vu par aucun modèle.

   Le découpage est écrit dans `backend/configs/splits/<cat>.json` (commité). Un découpage existant est
   relu, jamais refait sans `--resplit` ;
3. affiche le nombre d'images par split et par type de défaut ;
4. copie 2 images saines et 3 défectueuses du holdout dans `frontend/app/examples/<cat>/`.

Le script est idempotent : une image déjà en place n'est pas retéléchargée. Le train ne contient que des
images saines. En dev, `./data` est monté dans le conteneur `backend` sur `/data/datasets`.

## API

| Route | Entrée | Sortie |
|---|---|---|
| `GET /health` | | `{"status", "models"}` |
| `GET /models` | | `[{"name", "family", "needs_defect_images"}]` |
| `POST /infer` | multipart : `image`, `model`, `category` | `{"score", "is_defect", "heatmap_png", "boxes", "latency_ms", "model_name"}` |
| `POST /pipeline/run` | multipart : `image`, `category`, `graph` (JSON) | `{"steps", "is_defect", "score", "result", "output_mode"}` |
| `GET /benchmark` | | `{"rows", "message"}` |

- `heatmap_png` : PNG 8 bits en base64 (0 = 0.0, 255 = 1.0).
- `boxes` : `[x1, y1, x2, y2, confiance]` en pixels de l'image envoyée.
- Erreurs : `{"detail": "..."}` ; 404 modèle inconnu, 422 image ou graphe invalide.
- Les inférences passent une par une (un seul GPU).

Exemple :

```bash
curl -F image=@screw.png -F model=fake-statistique -F category=screw http://127.0.0.1:8000/infer
```

### Format de `backend/results/benchmark.json`

Lu tel quel par l'API et affiché par l'onglet Benchmark, jamais recalculé. Un champ absent ou `null`
donne une cellule vide.

```json
{"rows": [{"model": "...", "family": "...", "dataset": "...", "hardware": "cpu",
           "auroc_image": null, "auroc_pixel": null, "f1": null, "latency_ms": null,
           "needs_defect_images": null, "per_category": {"bottle": null}}]}
```

### Pipeline

L'onglet Pipeline construit un graphe au schéma v1 défini dans `backend/src/inspector/pipeline/graph.py` ;
l'API le valide et l'exécute. `gradio_workflowbuilder` 0.0.1 exige `gradio<6` et propose des nœuds orientés
agents LLM : l'onglet utilise donc une liste d'étapes configurables.

## Étendre : ajouter un détecteur

Un détecteur enregistré expose :

| Membre | Description |
|---|---|
| `name`, `family` | identifiant et famille affichés dans l'UI |
| `needs_defect_images` | `True` si l'entraînement demande des images défectueuses |
| `load()`, `unload()` | chargement et libération des poids (GPU) |
| `predict(image, category) -> Result` | score normalisé dans [0, 1], heatmap HxW dans [0, 1], boîtes facultatives |

Les détecteurs réels sont chargés depuis le paquet `inspector.detectors` (dans `backend/src/`) au
démarrage de l'API. Ses dépendances (timm, anomalib, ultralytics…) s'ajoutent à
`backend/requirements.txt`.

## Tests et qualité

```bash
make test                                       # les deux services, dans Docker
docker compose run --rm --build --no-deps -e INSPECTOR_FAKE=1 backend pytest tests/test_core.py::test_cycle_rejected
cd backend  && pytest                           # sans Docker ni torch
cd frontend && pytest
```

Hors Docker, installer d'abord `requirements.txt` et `requirements-dev.txt` dans chaque service.

## Déploiement

### Production

La prod tourne sur une VM du homelab équipée d'un GPU NVIDIA.

```bash
make prod-up      # build + démarrage, retire les conteneurs orphelins
make prod-logs
make gpu-check    # l'api doit voir une seule carte
make prod-down
```

L'UI écoute sur le port 7860 de la VM ; l'`api` reste interne au réseau Compose. Le reverse proxy, le DNS
et l'exposition au-delà de la VM ne relèvent pas de ce dépôt. `MEM_LIMIT` (6g par défaut) limite la
mémoire de l'`api`.

Les deux images partent de `python:3.11-slim-trixie` (Debian 13), épinglée par digest et mise à jour
(`apt-get upgrade`) au build. L'`api` n'utilise pas d'image `nvidia/cuda` : CUDA 12.6 et cuDNN arrivent
avec le wheel torch cu126 ; seul le pilote vient de l'hôte, monté par le NVIDIA Container Toolkit. Les
conteneurs tournent en `read_only`, sans capacités, sous l'uid 10001. Pour vérifier les vulnérabilités :
`docker scout quickview local://defect-inspector-api:prod`.

### Poids des modèles

Les poids entraînés sont publiés sur un dépôt public du Hugging Face Hub
([`Jihlrook/defect-inspector-weights`](https://huggingface.co/Jihlrook/defect-inspector-weights) par
défaut, `INSPECTOR_WEIGHTS_REPO`), qui reprend l'arborescence `<modèle>/<catégorie>/` et `meta.json`.

```bash
make train MODEL=patchcore CATEGORIES=metal_nut           # machine d'entraînement (GPU)
make publish-weights MODEL=patchcore CATEGORIES=metal_nut # HF_TOKEN en écriture dans .env
```

À chaque `make prod-up`, le service `weights-sync` démarre avant l'`api` :

1. il télécharge les dossiers absents en local, ou dont le `meta.json` publié a un `trained_at` plus récent, d'abord à part puis
   mis en place par renommage (jamais de poids partiels) ; des poids entraînés sur place, plus récents que la
   version publiée ou absents du dépôt, sont conservés (un avertissement invite à les publier) ;
2. il charge chaque détecteur une fois et prépare chaque catégorie, ce qui télécharge dans le volume `hf-cache` les
   modèles pré-entraînés (backbones, modèle Mistral) et vérifie que les poids se chargent ;
3. l'`api` démarre ensuite, sans téléchargement au premier appel.

Hub injoignable : les poids déjà présents sont conservés et l'`api` démarre quand même. Pour figer une
version, `INSPECTOR_WEIGHTS_REVISION` accepte une branche, un tag ou un commit du dépôt. Les poids publiés
sont dérivés de MVTec AD (CC BY-NC-SA 4.0, non commercial) ; ceux de YOLO sont aussi sous AGPL-3.0.

### Intégration et déploiement continus

| Workflow | Déclencheur | Action |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | push sur `dev`, pull request vers `dev` ou `main`, manuel | tests et lint ruff back et front (ubuntu-latest, détecteurs factices), génération Doxygen en échec sur tout avertissement (sans bloquer le déploiement), build de l'image `ui` |
| [`deploy.yml`](.github/workflows/deploy.yml) | push sur `main` (sauf doc seule), manuel | `ci.yml` (la doc n'y bloque pas), puis `make prod-up` sur le runner auto-hébergé, attente de la santé des conteneurs, `gpu-check` |
| [`docs.yml`](.github/workflows/docs.yml) | push sur `main` touchant le code ou la doc, manuel | génération Doxygen et publication sur GitHub Pages |

Prérequis sur l'hôte du runner : Docker + Compose v2, `make`, NVIDIA Container Toolkit, et un utilisateur
autorisé à lancer `docker`. Côté dépôt, aucun secret n'est nécessaire (variable Actions `MEM_LIMIT`
seulement si elle diffère de 6g).

## Documentation

La documentation de référence est générée par Doxygen depuis `backend/src/inspector/` et `frontend/app/`,
et publiée sur **[docs-defect-inspector.gvrt.fr](https://docs-defect-inspector.gvrt.fr/namespaces.html)**.

```bash
bash docs/build.sh   # puis ouvrir docs/html/index.html (Doxygen, et Graphviz pour les diagrammes)
```

## Contribuer

- Branches : `main` (production, déployée automatiquement), `dev` (intégration), branches de travail
  `feat/…`, `fix/…`, `ci/…` fusionnées dans `dev`.
- Toute pull request vers `dev` ou `main` doit passer la CI (`ci.yml`).
- Tout nouvel élément public est documenté (docstring Doxygen). En cas de changement d'architecture,
  mettre à jour `docs/mainpage.md`.

## Licence et attribution

Le code est distribué sous licence [MIT](LICENSE) © 2026 Jean-Luc Gauvrit.

**MVTec AD** : Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger, « A Comprehensive
Real-World Dataset for Unsupervised Anomaly Detection », CVPR 2019. © 2019 MVTec Software GmbH. Sous
licence [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) : **usage non commercial
uniquement**. Les images de `frontend/app/examples/` en sont extraites et restent sous cette licence. La
licence et le readme d'origine sont copiés dans `<DATA_DIR>/mvtec/`.
