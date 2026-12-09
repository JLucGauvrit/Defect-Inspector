"""Registre des détecteurs.

Contrat attendu de chaque détecteur enregistré (voir `Detector`) :
  - attributs `name`, `family`, `needs_defect_images`
  - `load()` / `unload()` pour libérer la VRAM entre deux modèles
  - `predict(image, category) -> Result` (image: ndarray HxWx3 uint8)
"""
from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from inspector.core.result import Result


class Detector(Protocol):
    name: str
    family: str
    needs_defect_images: bool

    def load(self) -> None: ...
    def unload(self) -> None: ...
    def predict(self, image: np.ndarray, category: str) -> Result: ...


_FACTORIES: dict[str, Callable[[], Detector]] = {}


def register(name: str, factory: Callable[[], Detector]) -> None:
    _FACTORIES[name] = factory


def available() -> list[str]:
    return list(_FACTORIES)


def get(name: str) -> Detector:
    try:
        return _FACTORIES[name]()
    except KeyError:
        raise KeyError(f"Modèle inconnu : {name!r}. Disponibles : {available()}") from None
