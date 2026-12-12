"""Résultat d'une inspection, partagé par tous les détecteurs."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Result:
    """Sortie standard d'un détecteur.

    score: score d'anomalie normalisé dans [0, 1].
    is_defect: verdict du détecteur à son seuil par défaut.
    heatmap: carte d'anomalie HxW float dans [0, 1], ou None.
    boxes: liste de (x1, y1, x2, y2, confiance) en pixels de l'image d'entrée.
    latency_ms: temps d'inférence mesuré, en millisecondes.
    model_name: nom du modèle dans le registre.
    """

    ## Score d'anomalie normalisé dans [0, 1].
    score: float
    ## Verdict du détecteur à son seuil par défaut.
    is_defect: bool
    ## Carte d'anomalie HxW float dans [0, 1], ou None (détecteurs à boîtes).
    heatmap: np.ndarray | None = None
    ## Boîtes (x1, y1, x2, y2, confiance) en pixels de l'image d'entrée.
    boxes: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    ## Temps d'inférence mesuré, en millisecondes.
    latency_ms: float = 0.0
    ## Nom du modèle dans le registre.
    model_name: str = ""
