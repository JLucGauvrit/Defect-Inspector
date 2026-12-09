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

    score: float
    is_defect: bool
    heatmap: np.ndarray | None = None
    boxes: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    latency_ms: float = 0.0
    model_name: str = ""
