"""!EfficientAD (anomalib 2.9.0, taille S) : approche professeur-élève.

Un professeur pré-entraîné (réseau de description de patchs, gelé), un élève et un auto-encodeur
sont comparés : l'écart élève/professeur et l'écart élève/auto-encodeur donnent la carte
d'anomalie. L'entraînement (`scripts/train_efficientad.py`) n'utilise que train/good, plus le jeu
de pénalité ImageNette ; les quantiles de normalisation des cartes et les bornes du score sont
calculés sur val.

Un seul fichier par catégorie, `efficientad.pt` (`torch.save`, relu avec `weights_only=True`) :
poids complets du modèle (professeur compris), quantiles, statistiques de normalisation du score.
L'inférence ne télécharge rien et n'écrit rien (prod en `read_only`).

torch et anomalib ne sont importés que dans `_setup()` ou dans les fonctions qui en ont besoin.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from inspector import weights
from inspector.detectors.base import CategoryDetector

## Fichier des poids d'une catégorie, sous `weights.model_dir("efficientad", cat)`.
CHECKPOINT = "efficientad.pt"
## Côté (pixels) des images vues par le modèle (prétraitement par défaut d'anomalib).
IMAGE_SIZE = 256
## Canaux de sortie du professeur (valeur par défaut d'anomalib, poids pré-entraînés fournis pour 384).
TEACHER_OUT_CHANNELS = 384
## Taille du modèle anomalib (`EfficientAdModelSize`) : "small" (S) ou "medium" (M).
MODEL_SIZE = "small"
## Plancher de la heatmap : 0 correspond au quantile 90 % des pixels sains de val (normalisation anomalib).
HEATMAP_FLOOR = 0.0


def build_model(model_size: str | None = None, teacher_out_channels: int | None = None):
    """!Modèle anomalib EfficientAD (torch pur, sans Lightning), poids non chargés.
    @param model_size "small" ou "medium", `MODEL_SIZE` par défaut.
    @param teacher_out_channels canaux de sortie du professeur, `TEACHER_OUT_CHANNELS` par défaut.
    @return `EfficientAdModel`.
    """
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel, EfficientAdModelSize

    return EfficientAdModel(teacher_out_channels=teacher_out_channels or TEACHER_OUT_CHANNELS,
                            model_size=EfficientAdModelSize(model_size or MODEL_SIZE), padding=False,
                            pad_maps=True)


def to_input(image: np.ndarray, size: int = IMAGE_SIZE):
    """!Image RGB uint8 HxWx3 vers tenseur (1, 3, size, size) float dans [0, 1].

    Même prétraitement qu'anomalib : redimensionnement antialiasé, sans normalisation ImageNet
    (le modèle l'applique lui-même).
    @param image tableau HxWx3 uint8.
    @param size côté de sortie.
    @return tenseur torch sur CPU.
    """
    import torch
    from torchvision.transforms.v2 import functional as F

    a = np.asarray(image)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    a = np.array(a[..., :3], dtype=np.uint8)  # copie inscriptible (torch refuse les tableaux en lecture seule)
    t = torch.from_numpy(a).permute(2, 0, 1).float().div(255.0)
    return F.resize(t, [size, size], antialias=True).unsqueeze(0)


def raw_outputs(model, batch) -> tuple[float, np.ndarray]:
    """!Score brut et carte d'anomalie (normalisée par les quantiles du modèle) d'une image.
    @param model `EfficientAdModel` en mode eval, sur le périphérique de `batch`.
    @param batch tenseur (1, 3, H, W) dans [0, 1].
    @return (score brut, carte HxW float32).
    """
    import torch

    with torch.no_grad():
        out = model(batch)
    amap = out.anomaly_map.detach().float().cpu().numpy().reshape(batch.shape[-2:])
    return float(out.pred_score.detach().float().cpu().reshape(-1)[0]), amap.astype(np.float32)


def scale(values, lo: float, hi: float) -> np.ndarray:
    """!Ramène linéairement [lo, hi] sur [0, 1], borné (fonction croissante).
    @param values scalaire ou tableau.
    @param lo valeur envoyée sur 0.
    @param hi valeur envoyée sur 1 (si hi <= lo, un écart minimal est utilisé).
    @return tableau float64 dans [0, 1].
    """
    span = max(float(hi) - float(lo), 1e-12)
    return np.clip((np.asarray(values, dtype=np.float64) - float(lo)) / span, 0.0, 1.0)


def normalize_score(raw: float, norm: dict) -> float:
    """!Score brut vers [0, 1] avec les bornes enregistrées (min et max des scores bruts de val).
    @param raw score brut (`raw_outputs`).
    @param norm dictionnaire avec `score_min`, `score_max`.
    @return score dans [0, 1].
    """
    return float(scale(raw, norm["score_min"], norm["score_max"]))


def normalize_map(amap: np.ndarray, norm: dict) -> np.ndarray:
    """!Carte d'anomalie vers [0, 1] : `heatmap_min` (pixel sain typique) vers 0, `heatmap_max` vers 1.
    @param amap carte HxW (`raw_outputs`).
    @param norm dictionnaire avec `heatmap_min`, `heatmap_max`.
    @return carte float32 dans [0, 1].
    """
    return scale(amap, norm["heatmap_min"], norm["heatmap_max"]).astype(np.float32)


class EfficientAdDetector(CategoryDetector):
    """!Détecteur EfficientAD-S, entraîné sur les seules images saines (train/good)."""

    name = "efficientad"
    family = "Prof-élève"
    needs_defect_images = False

    def _setup(self) -> None:
        """!Importe anomalib (vérifie qu'il est installé) ; les modèles sont construits par catégorie."""
        import anomalib.models.image.efficient_ad.torch_model  # noqa: F401

    def _load_category(self, category: str, path) -> dict[str, Any]:
        """!Relit `efficientad.pt` (aucun téléchargement : le professeur est dans le fichier).
        @param category catégorie MVTec (pour le message d'erreur si le fichier manque).
        @param path dossier des poids de la catégorie.
        @return état : modèle en mode eval, statistiques de normalisation, taille d'entrée.
        @throws WeightsMissingError `efficientad.pt` absent alors que meta.json est présent.
        """
        if not (path / CHECKPOINT).is_file():
            raise weights.WeightsMissingError(self.name, category)
        import torch

        ckpt = torch.load(path / CHECKPOINT, map_location="cpu", weights_only=True)
        model = build_model(ckpt.get("model_size", MODEL_SIZE),
                            int(ckpt.get("teacher_out_channels", TEACHER_OUT_CHANNELS)))
        model.load_state_dict(ckpt["state_dict"])
        model.to(self.device).eval()
        return {"model": model, "norm": {k: float(v) for k, v in ckpt["norm"].items()},
                "image_size": int(ckpt.get("image_size", IMAGE_SIZE))}

    def _infer(self, state: dict[str, Any], image: np.ndarray, category: str):
        """!Score normalisé dans [0, 1] et heatmap = carte d'anomalie normalisée ; pas de boîtes."""
        batch = to_input(image, state["image_size"]).to(self.device)
        raw, amap = raw_outputs(state["model"], batch)
        return normalize_score(raw, state["norm"]), normalize_map(amap, state["norm"]), []
