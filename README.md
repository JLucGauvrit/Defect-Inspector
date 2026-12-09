# Defect Inspector

Détection de défauts industriels : 4 approches comparées sur MVTec AD.
Interface Gradio à 4 onglets : Inspection, Comparaison, Benchmark, Pipeline.

## Lancer en local (sans GPU)

```bash
cp .env.example .env
make dev          # http://localhost:7860, détecteurs factices, rechargement auto
make dev-gpu      # avec la vraie carte (GPU_UUID requis)
make test
```

Sans Docker : `pip install -r requirements.txt`, puis
`INSPECTOR_FAKE=1 PYTHONPATH=.:src python -m app.app`.

## Prod (homelab)

```bash
docker network create caddy        # une seule fois, si absent
cp .env.example .env               # facultatif : MEM_LIMIT (6g par défaut)
make prod-up
make prod-logs
make prod-gpu-check                # doit lister uniquement la RTX 2060 SUPER
make prod-down
```

Le bloc Caddy à ajouter est dans `Caddyfile.snippet` (defect.gvrt.fr).

### Déploiement continu

`.github/workflows/deploy.yml` : à chaque push sur `main`, les tests tournent sur un runner GitHub,
puis le runner auto-hébergé du homelab lance `make prod-up`, attend que le conteneur soit sain
et vérifie qu'il voit exactement une carte (la seule de la VM). Lancement manuel possible (onglet Actions).

Prérequis sur le dépôt : aucun (variable Actions `MEM_LIMIT` seulement si autre que 6g).
Prérequis sur l'hôte du runner : Docker + compose v2, make, NVIDIA Container Toolkit,
réseau `caddy`, utilisateur du runner autorisé à lancer docker.

## Contrat avec src/inspector

L'UI n'utilise que `inspector.core.registry` (`get`, `available`) et `Result`.
Un détecteur enregistré expose `name`, `family`, `needs_defect_images`,
`load()`, `unload()` et `predict(image, category) -> Result`.
Le score est normalisé dans [0, 1] ; la heatmap est HxW dans [0, 1].
Les détecteurs réels sont chargés depuis `inspector.detectors` (s'il existe).

## Format de results/benchmark.json

Lu tel quel par l'onglet Benchmark, jamais recalculé. Champs absents ou `null` : cellule vide.

```json
{"rows": [{"model": "...", "family": "...", "dataset": "...", "hardware": "cpu",
           "auroc_image": null, "auroc_pixel": null, "f1": null, "latency_ms": null,
           "needs_defect_images": null, "per_category": {"bottle": null}}]}
```

## Pipeline

Le graphe exporté suit le schéma v1 de `src/inspector/pipeline/graph.py` et est exécuté par ce module.
`gradio_workflowbuilder` 0.0.1 exige gradio<6 et propose des nœuds orientés agents LLM : l'onglet
utilise donc la liste d'étapes configurables.
