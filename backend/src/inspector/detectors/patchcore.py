"""!PatchCore (anomalib) : banque de mémoire de descripteurs de patchs sains.

Principe : un réseau pré-entraîné sur ImageNet (`wide_resnet50_2`, couches `layer2` et `layer3`)
décrit chaque patch de l'image ; l'entraînement range dans une banque de mémoire un sous-ensemble
représentatif (coreset) des patchs des images saines de `train/good`. À l'inférence, la distance de
chaque patch à son plus proche voisin dans la banque donne la carte d'anomalie, et le patch le plus
éloigné donne le score de l'image.

Le modèle est le `PatchcoreModel` PyTorch d'anomalib, utilisé sans l'`Engine` Lightning (voir
`scripts/train_patchcore.py`). Le fichier `patchcore.pt` d'une catégorie contient le `state_dict`
complet (extracteur de caractéristiques et banque de mémoire) et les bornes de normalisation
mesurées sur val : le rechargement construit le réseau avec `pre_trained=False` et ne télécharge
rien.

Score et carte bruts sont des distances : ils sont ramenés à [0, 1] par min-max avec les bornes
de val (`normalize`), le seuil de meta.json est calibré dans ce même espace.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from inspector.detectors.base import CategoryDetector

## Réseau de caractéristiques (nom timm), celui de l'article PatchCore.
BACKBONE = "wide_resnet50_2"
## Couches dont les caractéristiques sont concaténées.
LAYERS = ("layer2", "layer3")
## Voisins utilisés pour repondérer le score image (article PatchCore, défaut d'anomalib).
NUM_NEIGHBORS = 9
## Côté de l'image carrée donnée au réseau (prétraitement par défaut d'anomalib).
IMAGE_SIZE = 256
## Fichier des poids d'une catégorie, sous `weights.model_dir("patchcore", catégorie)`.
CHECKPOINT = "patchcore.pt"
## Moyenne ImageNet par canal (RVB).
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
## Écart type ImageNet par canal (RVB).
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(path) -> np.ndarray:
    """!Lit une image sur disque en RVB uint8 (les catégories en niveaux de gris sont converties).
    @param path chemin de l'image.
    @return tableau HxWx3 uint8.
    """
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def preprocess(image: np.ndarray, size: int) -> np.ndarray:
    """!Prétraitement d'anomalib par défaut : redimensionnement bilinéaire, normalisation ImageNet.
    @param image HxWx3 uint8 RVB (HxW accepté : niveaux de gris).
    @param size côté de l'image carrée produite.
    @return tableau 3 x size x size float32.
    """
    from PIL import Image

    a = np.asarray(image)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError(f"image RVB attendue (HxWx3), reçu {a.shape}")
    im = Image.fromarray(np.ascontiguousarray(a, dtype=np.uint8))
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    return np.ascontiguousarray(((x - MEAN) / STD).transpose(2, 0, 1))


def normalize(values, lo: float, hi: float) -> np.ndarray:
    """!Min-max vers [0, 1] avec des bornes mesurées sur val, valeurs hors bornes écrêtées.
    @param values score(s) ou carte brute (distances).
    @param lo borne basse (valeur ramenée à 0).
    @param hi borne haute (valeur ramenée à 1) ; si hi <= lo, tout ce qui dépasse lo vaut 1.
    @return tableau float32 de même forme dans [0, 1].
    """
    v = np.asarray(values, dtype=np.float32)
    span = float(hi) - float(lo)
    if span <= 0:
        return (v > lo).astype(np.float32)
    return np.clip((v - float(lo)) / span, 0.0, 1.0).astype(np.float32)


def build_model(pre_trained: bool, backbone: str = BACKBONE, layers=LAYERS, num_neighbors: int = NUM_NEIGHBORS):
    """!Construit le `PatchcoreModel` PyTorch d'anomalib (import lourd ici seulement).
    @param pre_trained True à l'entraînement (poids ImageNet téléchargés par timm dans HF_HOME),
           False au rechargement : les poids viennent alors du checkpoint.
    @param backbone réseau extracteur de caractéristiques (nom timm).
    @param layers couches du réseau dont les caractéristiques forment les patchs.
    @param num_neighbors nombre de plus proches voisins utilisés pour le score.
    @return module torch, banque de mémoire vide.
    """
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    return PatchcoreModel(layers=list(layers), backbone=backbone, pre_trained=pre_trained,
                          num_neighbors=num_neighbors)


@dataclass
class _State:
    """Modèle chargé pour une catégorie et ses bornes de normalisation."""

    ## Modèle anomalib avec sa banque de mémoire, en mode évaluation.
    model: Any
    ## Côté de l'image carrée en entrée du réseau, en pixels.
    image_size: int
    ## Score image brut ramené à 0 par la normalisation.
    image_min: float
    ## Score image brut ramené à 1 par la normalisation.
    image_max: float
    ## Score pixel brut ramené à 0 dans la heatmap.
    pixel_min: float
    ## Score pixel brut ramené à 1 dans la heatmap.
    pixel_max: float


class PatchCoreDetector(CategoryDetector):
    """!PatchCore : plus proche voisin dans une banque de patchs sains, une banque par catégorie."""

    ## Nom dans le registre et dossier des poids.
    name = "patchcore"
    ## Famille d'approche affichée dans l'UI.
    family = "Banque de mémoire"
    ## Entraîné sur les seules images saines.
    needs_defect_images = False

    def _setup(self) -> None:
        """!Vérifie que torch et anomalib s'importent (erreur claire dès load())."""
        import torch  # noqa: F401
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel  # noqa: F401

    def _load_category(self, category: str, path) -> _State:
        """!Recharge `patchcore.pt` sans retélécharger le réseau (`pre_trained=False`).
        @param category catégorie MVTec.
        @param path dossier des poids de la catégorie.
        @return état passé à `_infer`.
        """
        import torch

        ckpt = torch.load(Path(path) / CHECKPOINT, map_location="cpu", weights_only=True)
        model = build_model(pre_trained=False, backbone=ckpt["backbone"], layers=ckpt["layers"],
                            num_neighbors=ckpt["num_neighbors"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(self.device).eval()
        n = ckpt["normalization"]
        return _State(model=model, image_size=int(ckpt["image_size"]),
                      image_min=float(n["image_min"]), image_max=float(n["image_max"]),
                      pixel_min=float(n["pixel_min"]), pixel_max=float(n["pixel_max"]))

    def _infer(self, state: _State, image: np.ndarray, category: str):
        """!Score et carte d'anomalie normalisés ; PatchCore ne produit pas de boîtes."""
        import torch

        x = torch.from_numpy(preprocess(image, state.image_size)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = state.model(x)
        raw = float(out.pred_score.reshape(-1)[0])
        amap = out.anomaly_map.reshape(out.anomaly_map.shape[-2:]).float().cpu().numpy()
        score = float(normalize(raw, state.image_min, state.image_max))
        return score, normalize(amap, state.pixel_min, state.pixel_max), []
