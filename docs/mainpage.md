# Defect Inspector

Détection de défauts industriels : plusieurs approches (statistique, banque de mémoire,
reconstruction, détection supervisée) comparées sur le jeu de données MVTec AD, avec une
interface Gradio.

## Architecture

Deux services Docker, sur la même base `python:3.11-slim-trixie` épinglée par digest :

- **api** (`backend/`) : FastAPI, CUDA et torch, sur le GPU. Il porte le registre des détecteurs,
  l'inférence, l'exécution des pipelines et la lecture du benchmark. CUDA 12.6 et cuDNN viennent du
  wheel torch cu126, pas d'une image `nvidia/cuda`.
- **ui** (`frontend/`) : interface Gradio, sans torch ni GPU. Elle n'appelle que l'API, par HTTP.

## Organisation du code

| Emplacement | Rôle |
|---|---|
| `backend/src/inspector/core/result.py` | `Result` : sortie standard d'un détecteur (score, verdict, heatmap, boîtes, latence). |
| `backend/src/inspector/core/registry.py` | Registre des détecteurs et contrat `Detector` (`load`, `unload`, `predict`). |
| `backend/src/inspector/core/fake.py` | Détecteurs factices reproductibles (`INSPECTOR_FAKE=1`). |
| `backend/src/inspector/pipeline/graph.py` | Graphe de pipeline JSON (schéma v1) et son exécuteur. |
| `backend/src/inspector/pipeline/resident.py` | Détecteurs gardés chargés entre les requêtes : LRU borné par `INSPECTOR_MAX_LOADED` (4 par défaut), autres détecteurs déchargés si la VRAM annoncée (`vram_needed`) manque, tout déchargé puis nouvel essai sur mémoire épuisée. |
| `backend/src/inspector/bootstrap.py` | Enregistrement des détecteurs au démarrage de l'API. |
| `backend/src/inspector/detectors/__init__.py` | Liste des détecteurs réels ; `register_available` n'enregistre que ceux qui ont des poids (Clipstral excepté). |
| `backend/src/inspector/detectors/base.py` | `CategoryDetector` : poids chargés par catégorie au premier `predict`, latence de l'inférence seule, `unload` qui rend la mémoire (VRAM, cache CUDA, tas C via `malloc_trim` sous Linux). |
| `backend/src/inspector/weights.py` | Poids sous `INSPECTOR_WEIGHTS_DIR/<modèle>/<catégorie>/` et leur `meta.json` (version, date, seuil, métriques val). |
| `backend/src/inspector/hub.py` | Poids sur le Hugging Face Hub : publication (`push`), synchronisation de la prod (`pull`) et préchauffage des détecteurs (`warmup`), lancés par le service `weights-sync`. |
| `backend/src/inspector/calibration.py` | Seuil de décision calibré sur val (F1 maximal). |
| `backend/src/inspector/data/splits.py` | Lecture des données préparées et du découpage ; garde-fou contre le holdout. |
| `backend/src/inspector/benchmark.py` | Lecture de `results/benchmark.json`. |
| `backend/src/inspector/data/mvtec.py` | MVTec AD depuis l'export FiftyOne Voxel51/mvtec-ad : format MVTec standard, découpage val / holdout. Appelé par `backend/scripts/prepare_data.py`. |
| `backend/src/inspector/api/app.py` | Routes FastAPI : `/health`, `/models`, `/categories`, `/infer`, `/pipeline/run`, `/benchmark`. |
| `backend/src/inspector/api/schemas.py` | Schémas JSON de l'API et encodage de la heatmap (PNG 8 bits). |
| `frontend/app/client.py` | Client HTTP de l'API : seul lien entre l'interface et les modèles. |
| `frontend/app/app.py` | Assemblage de l'interface Gradio : en-tête (nombre de modèles réel, lien vers le dépôt de poids `INSPECTOR_WEIGHTS_REPO`) et pied de page d'attribution MVTec AD. |
| `frontend/app/common.py` | Rendu des images (heatmap, masque, boîtes), erreurs, noms d'affichage des modèles (`display_name`), exemples et galerie d'exemples (`example_rows`, `example_gallery`) partagés par les onglets. |
| `frontend/app/tabs/` | Onglets Inspection, Comparaison, Benchmark et Pipeline. |

## Flux d'une inspection

1. Au démarrage de l'API, `inspector.bootstrap` enregistre les détecteurs dans le registre
   (les vrais via `inspector.detectors`, ou les factices si `INSPECTOR_FAKE=1`).
2. Un onglet envoie l'image à `POST /infer` via `app.client`.
3. L'API appelle `inspector.pipeline.graph.infer` : le modèle est chargé à sa première requête puis
   gardé en mémoire (`inspector.pipeline.resident`). Au-delà de `INSPECTOR_MAX_LOADED` modèles, le
   moins récemment utilisé est déchargé ; sur mémoire épuisée, tous le sont avant un nouvel essai.
   Les inférences passent une par une, et l'arrêt de l'API décharge tout.
4. Le résultat revient en JSON (heatmap en PNG), est décodé par `app.client` puis affiché par
   les fonctions de `app/common.py`.

L'onglet Benchmark ne fait aucun calcul : l'API relit `results/benchmark.json`, produit par
`backend/scripts/evaluate.py` (voir Benchmark).

## Entraînement

`backend/scripts/train.py --model <nom> --categories ...` appelle `scripts/train_<modèle>.py`, qui
n'utilise que `train` et `val`, écrit les poids sous `INSPECTOR_WEIGHTS_DIR/<modèle>/<catégorie>/`,
calibre le seuil sur val (F1 maximal) puis écrit `meta.json` en dernier. `make train MODEL=...
CATEGORIES=...` le lance dans le service Compose `train` (profil `tools`, GPU). Les volumes de poids
et de cache portent les noms de ceux de la prod : sur la VM, l'api de prod lit directement les poids
entraînés.

Les poids sont publiés sur un dépôt public du Hugging Face Hub (`make publish-weights`). En prod, le
service `weights-sync` les télécharge avant l'api (seulement ceux qui sont plus récents que les poids locaux) puis charge chaque
détecteur une fois, pour que les modèles pré-entraînés soient déjà dans le volume `hf-cache`.

Sans `INSPECTOR_FAKE=1`, un détecteur n'est enregistré que s'il a des poids pour au moins une
catégorie (Clipstral excepté), et `/health` répond 503 tant qu'aucun n'est enregistré.
`/categories` donne les catégories qui ont un découpage et qu'au moins un modèle enregistré sait
traiter ; l'interface en remplit la liste « Catégorie MVTec ».

## Benchmark

`backend/scripts/evaluate.py` (`make eval`, variables facultatives `EVAL_MODELS` et `CATEGORIES`, en
ligne de commande ou dans l'environnement) remplit le registre comme l'API (détecteurs qui ont des
poids), puis évalue chaque détecteur sur chaque catégorie qui a des poids, avec les seules images du
holdout : ni train ni val n'entrent dans les métriques. Le détecteur est chargé puis déchargé autour
de chaque catégorie, pour ne jamais garder en VRAM les modèles de plusieurs catégories. Il écrit
`backend/results/benchmark.json`, une ligne par modèle au schéma de `inspector.benchmark` :

- AUROC image (score) et AUROC pixel (heatmaps et masques ramenés à 256 x 256), F1 au seuil calibré sur
  val lu dans `meta.json` (jamais recalibré sur le holdout) ; la valeur d'une ligne est la moyenne des
  catégories, null si l'une d'elles n'est pas calculable ;
- latence : moyenne de `latency_ms`, les 5 premières images de chaque catégorie exclues (chauffe) ;
- `per_category` : AUROC image de chaque catégorie ; `hardware` : périphérique réellement utilisé.

Aucune valeur n'est inventée : une métrique impossible vaut null (une seule classe dans le holdout,
pas de heatmap, masque absent, pas de seuil dans `meta.json`, moins de 6 images pour la latence). Le
fichier contient aussi, hors des lignes, le détail par catégorie (`details`).

Le fichier est réécrit avec les seuls modèles évalués : `--merge` garde les lignes des autres modèles,
et un modèle dont l'évaluation échoue garde toujours sa ligne précédente (avec un avertissement). Un
fichier existant illisible est remplacé, avec un avertissement. Le vrai benchmark est produit sur la
VM GPU puis commité.

## Données

`backend/scripts/prepare_data.py --categories ...` télécharge les catégories demandées dans
`INSPECTOR_DATA_DIR/mvtec/` (format lu par Anomalib) et coupe le test en `val` (seuils, images de
défauts pour YOLO) et `holdout` (benchmark final), découpage commité dans `backend/configs/splits/`.
MVTec AD est sous licence CC BY-NC-SA 4.0 : usage non commercial.

## Lancer l'application

- `docker compose up --build --watch` : les deux services en local avec le GPU, rechargement automatique ;
- `INSPECTOR_FAKE=1` : détecteurs factices, aucune valeur n'est réelle ;
- documentation interactive de l'API : `http://127.0.0.1:8000/docs` en dev.
