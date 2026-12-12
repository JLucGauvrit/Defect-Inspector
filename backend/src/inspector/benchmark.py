"""Lecture de results/benchmark.json : rien n'est recalculé.

Schéma attendu (toutes les métriques sont optionnelles, une valeur absente
s'affiche comme vide) :
  {"rows": [{"model": str, "family": str, "dataset": str, "hardware": "cpu"|"gpu",
             "auroc_image": float|null, "auroc_pixel": float|null, "f1": float|null,
             "latency_ms": float|null, "needs_defect_images": bool|null,
             "per_category": {"bottle": float, ...}}]}
Une liste JSON de lignes est aussi acceptée.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("inspector")

## Racine du back (dossier qui contient src/ et results/).
ROOT = Path(__file__).resolve().parents[2]


def _path() -> Path:
    """!@return le chemin du fichier de benchmark : INSPECTOR_BENCHMARK_PATH, sinon results/benchmark.json."""
    return Path(os.environ.get("INSPECTOR_BENCHMARK_PATH", ROOT / "results" / "benchmark.json"))


def load_rows() -> tuple[list[dict], str]:
    """!Lit le fichier de benchmark.
    @return (lignes, message) ; message vide si tout va bien, sinon explication pour l'utilisateur.
    """
    p = _path()
    if not p.exists():
        return [], f"Fichier `{p.name}` introuvable : aucun résultat à afficher. Lance le benchmark pour le générer."
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("benchmark illisible : %s", exc)
        return [], f"Fichier `{p.name}` illisible ou invalide (JSON). Aucun résultat affiché."
    rows = data.get("rows", []) if isinstance(data, dict) else data
    rows = [r for r in rows if isinstance(r, dict) and r.get("model")] if isinstance(rows, list) else []
    if not rows:
        return [], f"Fichier `{p.name}` vide : aucun résultat à afficher."
    return rows, ""
