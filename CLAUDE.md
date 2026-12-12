# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commandes

- `docker compose up --build --watch` (ou `make dev`) : `backend` + `gradio` en local avec le GPU (`count: 1`), Compose Watch : toute modification dans `backend/` (ou `frontend/`) est copiée (`sync`) dans `/workspace` du conteneur, que `uvicorn --reload` (ou `gradio dev.py`) recharge à chaud ; `Dockerfile` et `requirements*.txt` déclenchent un rebuild. `docker-compose.yaml` n'est pas surveillé : relancer `up`. Sans `INSPECTOR_FAKE=1` devant, seuls les détecteurs qui ont des poids sont enregistrés ; sans aucun poids, `/health` répond 503 et l'UI ne démarre pas (elle attend une api saine). `make` n'est pas installé sur le poste Windows de dev : utiliser les commandes `docker compose` du `Makefile`.
- Poste de dev : Windows, Docker Desktop, une seule carte GeForce MX350 (Pascal sm_61, 2 Go, ~1,5 Go libres). torch 2.14.1+cu126 y tourne (le wheel embarque sm_60, compatible). Prod : une RTX 2060 SUPER (sm_75). Un modèle qui tient en prod peut manquer de VRAM en dev.
- `make test` : pytest des deux services ; un seul test : `docker compose run --rm --build --no-deps -e INSPECTOR_FAKE=1 backend pytest tests/test_core.py::test_cycle_rejected`
- Hors Docker : `cd backend && pytest` (config dans `backend/pyproject.toml`), `cd frontend && pytest`. Le back se teste sans torch.
- Données : `cd backend && python scripts/prepare_data.py --categories metal_nut screw carpet` (ou `docker compose run --rm --build prepare-data ...`, `make data`). Écrit `data/mvtec/<cat>/` (racine du dépôt, `INSPECTOR_DATA_DIR`), `backend/configs/splits/<cat>.json` et `frontend/app/examples/<cat>/`.
- Entraînement : `make train MODEL=patchcore CATEGORIES=metal_nut` (virgules ou espaces, `BATCH_SIZE=4` par défaut), `make train-all` ; équivalent `docker compose run --rm --build train scripts/train.py --model <m> --categories <cat>`. Modèles : `patchcore`, `efficientad`, `yolo11n`, `clipstral`. Hors Docker : `cd backend && python scripts/train.py ...` (dépendances de `requirements-ml.txt`).
- Poids : `make publish-weights MODEL=... CATEGORIES=...` (dépôt public `INSPECTOR_WEIGHTS_REPO`, `HF_TOKEN` en écriture dans `.env`), `make pull-weights` (poids publiés vers le volume, puis préchauffage). En prod, le service `weights-sync` fait `python -m inspector.hub sync` avant l'`api` à chaque `make prod-up`.
- Lint : `ruff check backend frontend` (règles fixées dans `ruff.toml` à la racine).
- `make prod-up | prod-logs | prod-down | gpu-check` (fichier `docker-compose.prod.yaml`)
- CI : `.github/workflows/ci.yml`, à chaque push sur `dev` (fusions comprises) et pour chaque pull request vers `dev` ou `main` : pytest + `ruff check` des deux services (ubuntu-latest, `INSPECTOR_FAKE=1`, `fail-fast: false`), `bash docs/build.sh --strict` (échec sur tout avertissement Doxygen, mais jamais bloquant pour le déploiement : `deploy.yml` appelle `ci.yml` avec `docs-non-bloquante: true`, d'où `continue-on-error` sur le job `docs`), `bash tests/compose/check_prod.sh` (job `compose` : structure de `docker-compose.prod.yaml`, puis `up --wait` réel avec les images bouchons de `tests/compose/`), build de l'image `ui` de prod. L'image `api` (CUDA) n'est construite qu'au déploiement.
- CD : `.github/workflows/deploy.yml`, à chaque push sur `main` sauf s'il ne touche que la doc (`paths-ignore` : `docs/**`, `*.md`, `.claude/**`, `Doxyfile`, `docs.yml`) : `ci.yml` (appelé via `workflow_call` ; tests, lint et image `ui` bloquent, la doc non) puis `make prod-up` sur le runner auto-hébergé `[self-hosted, linux]` (`timeout-minutes: 90`), attente que `defect-inspector-api` et `defect-inspector-ui` soient sains, `gpu-check` et `torch.cuda.is_available()`. `MEM_LIMIT` vient de la variable Actions facultative (6g par défaut).

## Architecture

- Deux services. `api` (`backend/`) : FastAPI, CUDA 12.6 + torch 2.14.1+cu126 via uv, GPU. `ui` (`frontend/`) : Gradio sur python:3.11-slim, sans torch ni GPU.
- `backend/src/inspector/core/` : `Result`, registre (`get`, `available`, `register`), détecteurs factices (`fake.py`). Contrat figé : ne pas modifier.
- `backend/src/inspector/detectors/` : détecteurs réels. `__init__.py` (`SPECS`, `register_available`, appelé par `bootstrap`) n'enregistre un détecteur que si son module existe et qu'il a des poids pour au moins une catégorie (sauf `weights.WEIGHTS_OPTIONAL`, Clipstral). `base.py` : `CategoryDetector`, poids chargés par catégorie au premier `predict` (`load()` ne connaît pas la catégorie), latence autour de `_infer` seul, `unload()` oublie modèles et métadonnées, remet `device` à None puis `free_memory()` (gc, cache CUDA, `malloc_trim(0)` sous Linux) ; tout ce qu'un `_setup`/`_load_category` garde hors de `_models` doit être oublié dans `_release`. Imports lourds (anomalib, ultralytics, transformers) uniquement dans `load()`/`_setup()`.
- `backend/src/inspector/weights.py` : `$INSPECTOR_WEIGHTS_DIR/<modèle>/<cat>/` + `meta.json` écrit en dernier (version de la lib, date, seuil calibré, métriques val). Poids absents : `WeightsMissingError` (`LookupError`, 404 côté API).
- `backend/src/inspector/data/splits.py` : lecture des données préparées et du découpage (`items(cat, "val")`, `train_images`), `assert_no_holdout` à appeler sur tout ensemble d'entraînement ou de calibration. `calibration.py` : seuil F1 max sur val.
- `backend/src/inspector/hub.py` : poids sur le Hugging Face Hub. `pull` compare les `meta.json` (local / publié) et ne remplace un dossier local que par une version au `trained_at` plus récent (poids entraînés sur la VM sans `push` : gardés, avec un avertissement) ; télécharge dans `INSPECTOR_WEIGHTS_DIR/.incoming` puis renomme (ancienne version en `.<cat>.old`, restaurée par `recover` après un arrêt brutal ; les dossiers cachés ne comptent pas comme poids) ; ne supprime jamais un dossier local absent du dépôt. `warmup` charge chaque détecteur une fois et prépare chaque catégorie (`CategoryDetector.prepare`), sans laisser sortir aucune erreur pour remplir `hf-cache`. `sync` sort en 0 si le Hub est injoignable (`--strict` pour 1).
- `backend/scripts/train.py` : point d'entrée, appelle `scripts/train_<module>.py::train(category, batch_size) -> Path` (un fichier par modèle).
- `backend/src/inspector/pipeline/graph.py` : schéma JSON v1 du pipeline, `infer` (via `resident.CACHE` : détecteur chargé au premier usage puis gardé), `run`.
- `backend/src/inspector/pipeline/resident.py` : `DetectorCache`, détecteurs gardés chargés entre les requêtes. LRU borné en nombre (`INSPECTOR_MAX_LOADED`, 4 par défaut : l'onglet Comparaison appelle les quatre modèles tour à tour) ; sur mémoire épuisée (`torch.cuda.OutOfMemoryError`, `MemoryError`), tout est déchargé puis un seul nouvel essai. Verrou propre (en plus de `_gpu_lock`), tenu pendant toute la prédiction. Un détecteur remplacé ou retiré du registre est déchargé au prochain accès. Le lifespan de l'API vide le cache à l'arrêt ; aucun préchargement au démarrage (le préchauffage de `weights-sync` est un autre processus : il remplit `hf-cache`, pas la mémoire de l'api).
- `backend/src/inspector/data/mvtec.py` : MVTec AD depuis l'export FiftyOne `Voxel51/mvtec-ad` (`samples.json`, pas `datasets.load_dataset()` qui perd les labels). Test coupé en `val` / `holdout` (graine fixe, stratifié par défaut) ; un découpage commité est relu, jamais refait sans `--resplit`. `holdout` n'est vu par aucun modèle.
- `backend/src/inspector/api/` : routes (`app.py`, dont `GET /categories` : découpage présent et modèle enregistré capable de la traiter) et schémas JSON (`schemas.py`). Un verrou sérialise les inférences (un seul GPU). `bootstrap.py` remplit le registre au démarrage, `benchmark.py` lit `backend/results/benchmark.json`.
- `frontend/app/client.py` : seul lien UI -> API (`INSPECTOR_API_URL`). La liste « Catégorie MVTec » vient de `GET /categories` (`category_names`). Le front n'importe jamais `inspector`. `app/app.py` assemble ; un fichier par onglet dans `app/tabs/` ; `app/common.py` : rendu d'images et erreurs.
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
- Dépendances ML dans `backend/requirements-ml.txt`, installées par le Dockerfile après torch avec torch/torchvision en contrainte ; jamais d'extra `anomalib[cu126]` (il remplacerait le wheel). La CI ne les installe pas : tests concernés avec `pytest.importorskip`.
- Volumes `weights` et `hf-cache` : même nom (`defect-inspector_weights`, `defect-inspector_hf-cache`) en dev et en prod, pour que l'api de prod lise les poids entraînés par le service `train` ; celui-ci rend les fichiers à l'uid 10001 (utilisateur de prod) en sortie. `HF_HOME`, `TORCH_HOME` (`/data/hf/torch`) et `INSPECTOR_WEIGHTS_DIR` sont fixés dans l'étage `base` du Dockerfile (prod en `read_only`). L'image de prod copie `configs/` (découpages lus par `/categories`).
- `weights-sync` (prod) a besoin du GPU et du même `mem_limit` que l'`api` (préchauffage) ; `api` en dépend (`service_completed_successfully`) : s'il échoue, l'api ne démarre pas. Il sort en 0 quand le Hub est injoignable ou qu'un détecteur ne se charge pas (erreurs dans ses logs : `docker logs defect-inspector-weights-sync`). Il n'a pas de `build` : il réutilise l'image `defect-inspector-api:prod` construite par `api` (`pull_policy: never`). Un `build` sur les deux exportait et décompressait l'image CUDA deux fois en parallèle et a fait tomber la VM pendant un déploiement ; `tests/compose/check_prod.sh` le vérifie.
- Sur la VM, ne jamais lancer `docker compose down -v` avec le fichier dev : les volumes nommés sont ceux de la prod (poids perdus).
- L'enregistrement des détecteurs et la liste des catégories de l'UI sont figés au démarrage : après un `make train`, redémarrer `api` puis `ui` (`make prod-up` suffit sur la VM). Avant tout entraînement, l'api de prod répond 503 et l'ui ne démarre pas.
- Détecteurs résidents : la première requête à chaque modèle paie son chargement (Clipstral : jusqu'à ~85 s sur CPU), les suivantes non ; `latency_ms` ne mesure toujours que `_infer`. Une prédiction qui lève une erreur ordinaire laisse le détecteur chargé (`_ensure` n'enregistre une catégorie qu'une fois chargée). PatchCore garde un modèle par catégorie servie : avec beaucoup de catégories, la VRAM peut s'épuiser, d'où le nouvel essai après déchargement général. Machine sans GPU et avec peu de RAM : `INSPECTOR_MAX_LOADED=1`.
- `train` monte `./backend/results` : `benchmark.json` écrit par l'évaluation est à commiter (la prod le copie dans l'image).
- Gortex suit le dépôt : préfixer les chemins par `Defect-Inspector/` (plusieurs dépôts suivis ont un `README.md`). Il signale à tort `_lifespan` comme code mort et les routes comme sans consommateur (appels httpx de `client.py` non reliés).

## Documentation

Générée par Doxygen depuis `backend/src/inspector/` et `frontend/app/`, page d'accueil `docs/mainpage.md` (voir `Doxyfile`). En ligne : https://docs-defect-inspector.gvrt.fr/namespaces.html

- En local : `bash docs/build.sh` (`--strict` : sortie en 1 sur avertissement, comme la CI), puis ouvrir `docs/html/index.html` (`docs/html/` est ignoré par git). Graphviz (`dot`)
  est nécessaire pour les diagrammes de classes.
- CI : `.github/workflows/docs.yml` génère et déploie sur GitHub Pages à chaque push sur `main` touchant `backend/src/`,
  `frontend/app/`, `docs/`, `Doxyfile` ou le workflow ; lancement manuel possible, depuis `main` seulement (job
  sauté sur une autre branche). Les deux workflows passent par `docs/build.sh` : un avertissement Doxygen fait
  échouer `ci.yml` (donc la pull request), et n'est qu'une annotation `::warning::` dans `docs.yml`. Le dépôt doit
  avoir Settings > Pages > Source = "GitHub Actions".
- `HIDE_UNDOC_MEMBERS = YES` : une fonction, classe ou module sans docstring n'apparaît pas. Documenter tout nouvel
  élément public : sinon avertissement, et la CI échoue.
- Style : une docstring `"""..."""` simple est affichée telle quelle. Pour une doc formatée, commencer par `"""!` et
  utiliser `@param`, `@return`, `@throws`. Documenter les attributs avec un commentaire `##` sur la ligne au-dessus.
  Dès qu'un `@param` est présent, documenter tous les paramètres (sinon avertissement).
- Un `<cat>` ou `<modèle>` hors code est pris pour une balise HTML : avertissement, et le mot disparaît du rendu.
  L'écrire entre backticks, ou dans un bloc ```` ``` ```` pour une arborescence (un bloc indenté ne suffit pas).
- En ajoutant un module ou en changeant l'architecture, mettre à jour `docs/mainpage.md` en même temps que ce fichier.
