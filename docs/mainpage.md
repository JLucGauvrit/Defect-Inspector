# Defect Inspector

Détection de défauts industriels : plusieurs approches (statistique, banque de mémoire,
reconstruction, détection supervisée) comparées sur le jeu de données MVTec AD, avec une
interface Gradio.

## Architecture

Deux services Docker :

- **api** (`backend/`) : FastAPI, CUDA et torch, sur le GPU. Il porte le registre des détecteurs,
  l'inférence, l'exécution des pipelines et la lecture du benchmark.
- **ui** (`frontend/`) : interface Gradio, sans torch ni GPU. Elle n'appelle que l'API, par HTTP.

## Organisation du code

| Emplacement | Rôle |
|---|---|
| `backend/src/inspector/core/result.py` | `Result` : sortie standard d'un détecteur (score, verdict, heatmap, boîtes, latence). |
| `backend/src/inspector/core/registry.py` | Registre des détecteurs et contrat `Detector` (`load`, `unload`, `predict`). |
| `backend/src/inspector/core/fake.py` | Détecteurs factices reproductibles (`INSPECTOR_FAKE=1`). |
| `backend/src/inspector/pipeline/graph.py` | Graphe de pipeline JSON (schéma v1) et son exécuteur. |
| `backend/src/inspector/bootstrap.py` | Enregistrement des détecteurs au démarrage de l'API. |
| `backend/src/inspector/benchmark.py` | Lecture de `results/benchmark.json`. |
| `backend/src/inspector/data/mvtec.py` | MVTec AD depuis l'export FiftyOne Voxel51/mvtec-ad : format MVTec standard, découpage val / holdout. Appelé par `backend/scripts/prepare_data.py`. |
| `backend/src/inspector/api/app.py` | Routes FastAPI : `/health`, `/models`, `/infer`, `/pipeline/run`, `/benchmark`. |
| `backend/src/inspector/api/schemas.py` | Schémas JSON de l'API et encodage de la heatmap (PNG 8 bits). |
| `frontend/app/client.py` | Client HTTP de l'API : seul lien entre l'interface et les modèles. |
| `frontend/app/app.py` | Assemblage de l'interface Gradio. |
| `frontend/app/common.py` | Rendu des images (heatmap, masque, boîtes) et erreurs partagés par les onglets. |
| `frontend/app/tabs/` | Onglets Inspection, Comparaison, Benchmark et Pipeline. |

## Flux d'une inspection

1. Au démarrage de l'API, `inspector.bootstrap` enregistre les détecteurs dans le registre
   (les vrais via `inspector.detectors`, ou les factices si `INSPECTOR_FAKE=1`).
2. Un onglet envoie l'image à `POST /infer` via `app.client`.
3. L'API appelle `inspector.pipeline.graph.infer` : le modèle est chargé, prédit, puis déchargé
   pour libérer la VRAM. Les inférences passent une par une.
4. Le résultat revient en JSON (heatmap en PNG), est décodé par `app.client` puis affiché par
   les fonctions de `app/common.py`.

L'onglet Benchmark ne fait aucun calcul : l'API relit `results/benchmark.json`.

## Données

`backend/scripts/prepare_data.py --categories ...` télécharge les catégories demandées dans
`INSPECTOR_DATA_DIR/mvtec/` (format lu par Anomalib) et coupe le test en `val` (seuils, images de
défauts pour YOLO) et `holdout` (benchmark final), découpage commité dans `backend/configs/splits/`.
MVTec AD est sous licence CC BY-NC-SA 4.0 : usage non commercial.

## Lancer l'application

- `docker compose up --build` : les deux services en local avec le GPU, rechargement automatique ;
- `INSPECTOR_FAKE=1` : détecteurs factices, aucune valeur n'est réelle ;
- documentation interactive de l'API : `http://127.0.0.1:8000/docs` en dev.
