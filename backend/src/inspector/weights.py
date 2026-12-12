"""!Poids entraînés : `$INSPECTOR_WEIGHTS_DIR/<modèle>/<catégorie>/`.

Chaque dossier de poids contient les fichiers propres au modèle et un `meta.json` écrit par le
script d'entraînement :

    {"model": "patchcore", "category": "metal_nut", "library": "anomalib",
     "library_version": "2.9.0", "trained_at": "2026-12-11T10:00:00+00:00",
     "threshold": 0.42, "val_metrics": {"f1": 0.91, ...}, ...}

`meta.json` est écrit en dernier : sa présence signifie que l'entraînement est allé au bout.
Les poids d'une catégorie ne sont connus qu'à l'appel de `predict(image, category)` ; un
détecteur les charge donc au premier appel pour cette catégorie (voir `inspector.detectors.base`).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

## Racine du back (dossier qui contient src/, scripts/ et configs/).
BACKEND = Path(__file__).resolve().parents[2]
## Nom du fichier de métadonnées d'un dossier de poids.
META = "meta.json"
## Modèles utilisables sans poids entraînés (meta.json facultatif, seuil par défaut sinon).
WEIGHTS_OPTIONAL = frozenset({"clipstral"})


class WeightsMissingError(LookupError):
    """!Poids absents pour un modèle et une catégorie (message destiné à l'utilisateur)."""

    def __init__(self, model: str, category: str) -> None:
        """!
        @param model nom du modèle.
        @param category catégorie MVTec demandée.
        """
        super().__init__(f"Poids absents pour {model}/{category} : lance make train")
        ## Nom du modèle.
        self.model = model
        ## Catégorie MVTec demandée.
        self.category = category


def weights_dir() -> Path:
    """!Racine des poids : `INSPECTOR_WEIGHTS_DIR`, sinon `weights/` à la racine du dépôt."""
    return Path(os.environ.get("INSPECTOR_WEIGHTS_DIR") or BACKEND.parent / "weights")


def model_dir(model: str, category: str) -> Path:
    """!Dossier des poids d'un modèle pour une catégorie (pas forcément existant)."""
    return weights_dir() / model / category


def has_weights(model: str, category: str) -> bool:
    """!True si l'entraînement de ce modèle pour cette catégorie est allé au bout (meta.json)."""
    return (model_dir(model, category) / META).is_file()


def categories_with_weights(model: str) -> list[str]:
    """!Catégories pour lesquelles le modèle a des poids complets, triées.

    Les dossiers cachés (`.screw.old`, laissés par un remplacement interrompu) ne comptent pas.
    """
    root = weights_dir() / model
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if not p.name.startswith(".") and (p / META).is_file())


def require(model: str, category: str) -> Path:
    """!Dossier des poids, vérifié.
    @return le dossier, qui contient meta.json.
    @throws WeightsMissingError entraînement absent ou inachevé.
    """
    if not has_weights(model, category):
        raise WeightsMissingError(model, category)
    return model_dir(model, category)


def read_meta(model: str, category: str) -> dict[str, Any]:
    """!Métadonnées d'un dossier de poids.
    @throws WeightsMissingError entraînement absent ou inachevé.
    """
    return json.loads((require(model, category) / META).read_text(encoding="utf-8"))


def write_meta(model: str, category: str, *, library: str, library_version: str | None,
               threshold: float, val_metrics: dict[str, float | None],
               extra: dict[str, Any] | None = None) -> Path:
    """!Écrit meta.json, à appeler une fois tous les fichiers de poids en place.

    @param model nom du modèle.
    @param category catégorie MVTec.
    @param library bibliothèque d'entraînement (anomalib, ultralytics, transformers).
    @param library_version version installée, None si inconnue.
    @param threshold seuil de décision calibré sur val, dans l'espace du score [0, 1].
    @param val_metrics métriques mesurées sur val ; une valeur non calculée vaut None.
    @param extra champs propres au modèle (taille d'entrée, classes, ...).
    @return chemin de meta.json.
    @throws ValueError seuil hors de [0, 1].
    """
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"seuil hors de [0, 1] : {threshold} (le score est normalisé)")
    d = model_dir(model, category)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"model": model, "category": category, "library": library,
            "library_version": library_version,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "threshold": float(threshold),
            "val_metrics": {k: None if v is None else float(v) for k, v in val_metrics.items()},
            **(extra or {})}
    tmp = d / (META + ".part")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, d / META)
    return d / META
