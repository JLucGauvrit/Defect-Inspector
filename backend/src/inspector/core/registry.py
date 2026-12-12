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
    """!Contrat commun à tous les détecteurs, réels ou factices."""

    ## Nom dans le registre.
    name: str
    ## Famille d'approche affichée dans l'UI (statistique, banque de mémoire, détection supervisée...).
    family: str
    ## True si l'entraînement utilise des images défectueuses.
    needs_defect_images: bool

    def load(self) -> None:
        """!Prépare le modèle (périphérique, bibliothèques) avant la première prédiction."""
        ...

    def unload(self) -> None:
        """!Libère le modèle et la VRAM, pour laisser le GPU au détecteur suivant."""
        ...

    def predict(self, image: np.ndarray, category: str) -> Result:
        """!Inspecte une image.
        @param image image HxWx3 uint8 (RGB).
        @param category catégorie MVTec, qui choisit les poids.
        @return le `Result` de l'inspection.
        """
        ...


## Fabriques des détecteurs enregistrés, par nom ; une instance neuve est créée à chaque `get`.
_FACTORIES: dict[str, Callable[[], Detector]] = {}


def register(name: str, factory: Callable[[], Detector]) -> None:
    """!Enregistre (ou remplace) un détecteur.
    @param name nom du modèle.
    @param factory fonction sans argument qui crée le détecteur.
    """
    _FACTORIES[name] = factory


def available() -> list[str]:
    """!@return les noms des détecteurs enregistrés, dans l'ordre d'enregistrement."""
    return list(_FACTORIES)


def get(name: str) -> Detector:
    """!Crée une instance du détecteur demandé (non chargée).
    @param name nom du modèle.
    @return un nouveau détecteur.
    @throws KeyError si le nom n'est pas enregistré (le message liste les modèles disponibles).
    """
    try:
        return _FACTORIES[name]()
    except KeyError:
        raise KeyError(f"Modèle inconnu : {name!r}. Disponibles : {available()}") from None
