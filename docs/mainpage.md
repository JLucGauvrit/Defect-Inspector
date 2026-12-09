# Defect Inspector

Détection de défauts industriels : plusieurs approches (statistique, banque de mémoire,
reconstruction, détection supervisée) comparées sur le jeu de données MVTec AD, avec une
interface Gradio.

## Organisation du code

| Emplacement | Rôle |
|---|---|
| `src/inspector/core/result.py` | `Result` : sortie standard d'un détecteur (score, verdict, heatmap, boîtes, latence). |
| `src/inspector/core/registry.py` | Registre des détecteurs et contrat `Detector` (`load`, `unload`, `predict`). |
| `src/inspector/core/fake.py` | Détecteurs factices reproductibles pour développer l'UI sans GPU (`INSPECTOR_FAKE=1`). |
| `src/inspector/pipeline/graph.py` | Graphe de pipeline JSON (schéma v1) et son exécuteur. |
| `app/app.py` | Assemblage de l'interface Gradio. |
| `app/bootstrap.py` | Enregistrement des détecteurs au démarrage. |
| `app/common.py` | Rendu des images (heatmap, masque, boîtes) et erreurs partagés par les onglets. |
| `app/tabs/` | Onglets Inspection, Comparaison, Benchmark et Pipeline. |

## Flux d'une inspection

1. Au démarrage, `app/bootstrap.py` enregistre les détecteurs dans le registre
   (les vrais via `inspector.detectors`, ou les factices si `INSPECTOR_FAKE=1`).
2. Un onglet appelle `inspector.pipeline.graph.infer` : le modèle est chargé, prédit,
   puis déchargé pour libérer la VRAM.
3. Le `Result` obtenu est affiché par les fonctions de `app/common.py`.

L'onglet Benchmark ne fait aucun calcul : il relit `results/benchmark.json`.

## Lancer l'application

Avec `src/` dans le `PYTHONPATH` :

- `python -m app.app` : lancement normal sur le port 7860 ;
- `gradio dev.py --demo-name demo` : rechargement automatique pendant le développement ;
- `INSPECTOR_FAKE=1` : détecteurs factices, aucune valeur n'est réelle.
