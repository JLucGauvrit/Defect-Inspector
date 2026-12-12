"""!Socle commun des détecteurs réels.

`CategoryDetector` implémente le contrat `Detector` de `inspector.core.registry` :

- `load()` ne reçoit pas de catégorie : il choisit le périphérique et importe les bibliothèques
  lourdes (anomalib, ultralytics, transformers) via `_setup()` ;
- `predict(image, category)` charge au premier appel les poids de la catégorie
  (`_load_category`), puis mesure la latence autour de l'inférence seule (`_infer`) ;
- `unload()` oublie les modèles chargés (`_release`), remet le détecteur dans l'état d'avant `load()`
  puis rend la mémoire (`free_memory` : ramasse-miettes, cache CUDA, tas C sous Linux).

Une sous-classe définit `name`, `family`, `needs_defect_images` et les méthodes `_setup`,
`_load_category`, `_infer`, et si besoin `_release` : tout ce que `_setup` ou `_load_category`
gardent hors de `_models` doit y être oublié, sinon `unload()` ne rend pas la mémoire.
"""
from __future__ import annotations

import gc
import logging
import sys
import time
from typing import Any

import numpy as np

from inspector import weights
from inspector.core.result import Result
from inspector.data import splits

log = logging.getLogger("inspector")


def resize_heatmap(heatmap: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """!Ramène une carte d'anomalie à la taille de l'image (interpolation bilinéaire), bornée à [0, 1].
    @param heatmap carte HxW float.
    @param shape (hauteur, largeur) de l'image d'entrée.
    @return carte float32 de forme `shape`.
    """
    from PIL import Image

    h = np.asarray(heatmap, dtype=np.float32)
    if h.ndim > 2 and h.size == h.shape[-2] * h.shape[-1]:  # (1, H, W), (1, 1, H, W)
        h = h.reshape(h.shape[-2:])
    elif h.ndim == 3 and h.shape[-1] == 1:  # (H, W, 1)
        h = h[..., 0]
    if h.ndim != 2:
        raise ValueError(f"heatmap de forme inattendue : {h.shape}")
    if h.shape != tuple(shape):
        h = np.asarray(Image.fromarray(np.ascontiguousarray(h)).resize((shape[1], shape[0]), Image.BILINEAR),
                       dtype=np.float32)
    return np.clip(h, 0.0, 1.0)


def free_cuda() -> None:
    """!Ramasse-miettes Python puis vidage du cache CUDA (sans effet sans torch ou sans GPU)."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def trim_heap() -> bool:
    """!Rend au système la mémoire libre du tas C (`malloc_trim(0)` de la glibc), sous Linux seulement.

    Sans cet appel, la mémoire libérée par Python et torch reste souvent réservée par l'allocateur
    (fragmentation) : la RSS du processus ne baisse pas après `unload()`.
    @return True si l'appel a eu lieu, False hors Linux ou sans glibc (musl, bibliothèque introuvable).
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        return False
    return True


def free_memory() -> None:
    """!Rend la mémoire d'un modèle oublié : ramasse-miettes, cache CUDA, puis tas C (`trim_heap`).

    torch n'est pas importé ici : s'il ne l'a jamais été, aucune mémoire CUDA n'est à rendre
    (détecteurs factices, CI sans torch).
    """
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    trim_heap()


class CategoryDetector:
    """!Détecteur dont les poids dépendent de la catégorie MVTec."""

    ## Nom dans le registre, et dossier sous INSPECTOR_WEIGHTS_DIR.
    name: str = ""
    ## Famille d'approche affichée dans l'UI.
    family: str = ""
    ## True si l'entraînement utilise des images défectueuses (val).
    needs_defect_images: bool = False
    ## Seuil utilisé quand meta.json n'en fournit pas (modèles sans poids seulement).
    default_threshold: float = 0.5

    def __init__(self) -> None:
        """!Crée un détecteur vide : rien n'est importé ni chargé avant `load()`."""
        ## Périphérique choisi par load() ("cuda" ou "cpu"), None avant load().
        self.device: str | None = None
        ## État chargé par catégorie (modèle, prétraitement, ...), rempli par _load_category.
        self._models: dict[str, Any] = {}
        ## Métadonnées (meta.json) par catégorie.
        self._meta: dict[str, dict] = {}

    # --- à définir par les sous-classes ---

    def _setup(self) -> None:
        """!Imports lourds et choix du périphérique (appelé par load())."""

    def _load_category(self, category: str, path) -> Any:
        """!Charge les poids d'une catégorie.
        @param category catégorie MVTec.
        @param path dossier des poids, ou None pour un modèle sans poids.
        @return état passé à `_infer` (modèle, transformations, ...).
        """
        raise NotImplementedError

    def _infer(self, state: Any, image: np.ndarray, category: str) -> tuple[float, np.ndarray | None, list]:
        """!Inférence seule, sur un état déjà chargé.
        @return (score dans [0, 1], heatmap HxW ou None, boîtes (x1, y1, x2, y2, conf)).
        """
        raise NotImplementedError

    def _release(self) -> None:
        """!Libère ce que `_setup` a gardé en plus de `_models` (rien par défaut)."""

    def vram_needed(self, category: str) -> int:
        """!VRAM libre qu'il faudrait au prochain `predict` sur cette catégorie pour charger sur GPU.

        Consulté par `inspector.pipeline.resident.DetectorCache` avant chaque prédiction : si la VRAM libre
        est plus petite, les autres détecteurs chargés sont déchargés d'abord. À redéfinir par un détecteur
        qui, faute de VRAM, se replierait sur CPU sans lever d'erreur (Clipstral) ; les autres manquent
        de mémoire en levant `torch.cuda.OutOfMemoryError`, ce que le cache rattrape déjà.
        @param category catégorie MVTec de la prochaine prédiction.
        @return octets requis, 0 si rien n'est à charger sur GPU (0 par défaut).
        """
        return 0

    # --- contrat Detector ---

    def load(self) -> None:
        """!Prépare le détecteur ; les poids d'une catégorie viennent au premier predict()."""
        try:
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            self.device = "cpu"
        self._setup()

    def unload(self) -> None:
        """!Oublie tous les modèles chargés et rend la mémoire (VRAM, RAM).

        Le détecteur revient à l'état d'avant `load()` (`device` à None) : un `predict` sans nouveau
        `load()` lève RuntimeError au lieu de travailler sur un périphérique oublié.
        """
        self._models.clear()
        self._meta.clear()
        self._release()
        self.device = None
        free_memory()

    def _sync(self) -> None:
        """Attend la fin des calculs GPU en cours, pour une latence exacte (sans effet sur CPU)."""
        if self.device == "cuda":
            import torch

            torch.cuda.synchronize()

    def threshold(self, category: str) -> float:
        """!Seuil calibré sur val (meta.json), sinon `default_threshold` pour un modèle sans poids."""
        meta = self._meta.get(category) or {}
        t = meta.get("threshold")
        return float(t) if t is not None else self.default_threshold

    def prepare(self, category: str) -> None:
        """!Charge les poids d'une catégorie sans prédire (préchauffage, voir `inspector.hub.warmup`).
        @throws WeightsMissingError poids absents.
        @throws SplitMissingError catégorie sans découpage.
        """
        if self.device is None:
            raise RuntimeError(f"{self.name} : load() doit être appelé avant prepare()")
        self._ensure(category)

    def _ensure(self, category: str) -> Any:
        """!Renvoie l'état chargé d'une catégorie, en chargeant ses poids au premier appel.
        @param category catégorie MVTec.
        @return état produit par `_load_category`.
        @throws SplitMissingError si la catégorie n'a pas de découpage.
        @throws WeightsMissingError si les poids manquent (sauf modèle de `weights.WEIGHTS_OPTIONAL`).
        """
        if category in self._models:
            return self._models[category]
        splits.load_split(category)  # catégorie inconnue : message clair
        if self.name in weights.WEIGHTS_OPTIONAL and not weights.has_weights(self.name, category):
            path, meta = None, {}
        else:
            path = weights.require(self.name, category)
            meta = weights.read_meta(self.name, category)
        log.info("%s : chargement des poids %s", self.name, category)
        self._models[category] = self._load_category(category, path)
        self._meta[category] = meta
        return self._models[category]

    def predict(self, image: np.ndarray, category: str) -> Result:
        """!Analyse une image HxWx3 uint8 ; latence mesurée autour de l'inférence seule."""
        if self.device is None:
            raise RuntimeError(f"{self.name} : load() doit être appelé avant predict()")
        state = self._ensure(category)
        self._sync()
        t0 = time.perf_counter()
        score, heatmap, boxes = self._infer(state, image, category)
        self._sync()
        latency = (time.perf_counter() - t0) * 1000
        score = float(np.clip(score, 0.0, 1.0))
        if heatmap is not None:
            heatmap = resize_heatmap(heatmap, image.shape[:2])
        return Result(score=score, is_defect=score >= self.threshold(category), heatmap=heatmap,
                      boxes=[tuple(float(v) for v in b) for b in boxes], latency_ms=latency,
                      model_name=self.name)
