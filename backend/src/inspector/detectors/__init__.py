"""!Détecteurs réels, enregistrés au démarrage de l'API par `register_available` (voir `inspector.bootstrap`).

Chaque détecteur vit dans son module (`patchcore.py`, `efficientad.py`, `yolo.py`,
`clipstral.py`) et n'importe ses bibliothèques lourdes que dans `load()`. Un détecteur n'est
enregistré que si son module existe et s'il a des poids pour au moins une catégorie, sauf ceux de
`inspector.weights.WEIGHTS_OPTIONAL` (Clipstral, sans entraînement).
"""
from __future__ import annotations

import importlib
import logging

from inspector import weights
from inspector.core.registry import register

log = logging.getLogger("inspector")

## (nom dans le registre et sous INSPECTOR_WEIGHTS_DIR, module, classe), dans l'ordre d'affichage.
SPECS: list[tuple[str, str, str]] = [
    ("patchcore", "inspector.detectors.patchcore", "PatchCoreDetector"),
    ("efficientad", "inspector.detectors.efficientad", "EfficientAdDetector"),
    ("yolo11n", "inspector.detectors.yolo", "YoloDetector"),
    ("clipstral", "inspector.detectors.clipstral", "ClipstralDetector"),
]


def register_available() -> list[str]:
    """!Enregistre les détecteurs utilisables.
    @return noms enregistrés.
    """
    names = []
    for name, module, cls in SPECS:
        if name not in weights.WEIGHTS_OPTIONAL and not weights.categories_with_weights(name):
            log.info("%s : aucun poids sous %s, non enregistré", name, weights.weights_dir() / name)
            continue
        try:
            factory = getattr(importlib.import_module(module), cls)
        except ModuleNotFoundError as exc:
            if exc.name == module:
                log.info("%s : module %s absent, non enregistré", name, module)
            else:
                log.error("%s : import impossible (%s), non enregistré", name, exc)
            continue
        register(name, factory)
        names.append(name)
    return names

