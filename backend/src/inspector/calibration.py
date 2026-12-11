"""!Calibration du seuil de décision sur val (F1 maximal)."""
from __future__ import annotations

import numpy as np


def best_f1_threshold(scores, labels) -> tuple[float, float]:
    """!Seuil qui maximise le F1 de la classe « défaut » (verdict : score >= seuil).

    Tous les scores observés sont essayés comme seuil. À F1 égal, le seuil le plus haut est
    retenu (moins de fausses alertes).

    @param scores scores d'anomalie dans [0, 1].
    @param labels 1 (ou True) pour une image défectueuse, 0 sinon.
    @return (seuil, f1 obtenu sur ces données).
    @throws ValueError listes vides, de tailles différentes, ou sans aucune image défectueuse.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    if s.size == 0 or s.size != y.size:
        raise ValueError("scores et labels doivent être non vides et de même taille")
    if not y.any():
        raise ValueError("aucune image défectueuse : seuil F1 impossible à calibrer")
    best_t, best_f1 = 1.0, -1.0
    for t in np.unique(s):
        pred = s >= t
        tp = int(np.sum(pred & y))
        fp = int(np.sum(pred & ~y))
        fn = int(np.sum(~pred & y))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 >= best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, float(best_f1)
