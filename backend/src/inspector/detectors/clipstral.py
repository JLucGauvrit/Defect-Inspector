"""!Clipstral : détection zéro-shot avec Mistral Multimodal Embed (texte et image dans un même espace).

Le modèle `mistralai/Mistral-Multimodal-Embed-1B` (Apache 2.0, 1,24 G paramètres) encode l'image et
deux descriptions de la catégorie : « a photo of a flawless {cat} » et « a photo of a damaged {cat} ».
Le score est la probabilité de la seconde, obtenue par un softmax sur les similarités cosinus
multipliées par l'échelle de logits apprise du modèle. Ni heatmap ni boîtes.

Rien à entraîner : `scripts/train_clipstral.py` ne fait que calibrer le seuil sur val (meta.json).
Sans meta.json, le seuil par défaut (0,5) s'applique (`inspector.weights.WEIGHTS_OPTIONAL`).

Le code du modèle est distant (`trust_remote_code=True`) : la révision du dépôt Hugging Face est
épinglée par `DEFAULT_REVISION`, surchargeable par la variable d'environnement
`INSPECTOR_CLIPSTRAL_REVISION` (sha de commit). Le modèle est mis en cache sous `HF_HOME`.

Le même modèle sert toutes les catégories : il est chargé une fois, au premier besoin, puis gardé
jusqu'à `unload()`. Si la VRAM libre ne suffit pas, ou si le chargement sur GPU manque de mémoire,
il est chargé sur CPU (avertissement dans le journal). `vram_needed` annonce la VRAM requise : le cache
des détecteurs (`inspector.pipeline.resident`) décharge d'abord les autres modèles pour éviter ce repli.
"""
from __future__ import annotations

import importlib.util
import logging
import os
from typing import Any

import numpy as np

from inspector.detectors.base import CategoryDetector, free_cuda

log = logging.getLogger("inspector")

## Dépôt Hugging Face du modèle.
MODEL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
## Révision épinglée (commit du 2026-12-01) : le code distant exécuté est celui de ce commit.
DEFAULT_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
## Variable d'environnement qui remplace la révision épinglée.
REVISION_ENV = "INSPECTOR_CLIPSTRAL_REVISION"
## Variable d'environnement qui force le dtype (bfloat16, float16, float32) ; « auto » ou vide sinon.
DTYPE_ENV = "INSPECTOR_CLIPSTRAL_DTYPE"
## Descriptions comparées : saine (indice 0), défectueuse (indice 1).
PROMPTS = ("a photo of a flawless {}", "a photo of a damaged {}")
## Nombre de paramètres du modèle, pour estimer la mémoire des poids.
N_PARAMS = 1_241_600_000
## Marge de VRAM au-delà des poids (activations, contexte CUDA), en octets.
VRAM_MARGIN = 768 * 1024**2
## Taille en octets d'un paramètre selon le dtype.
DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


def revision() -> str:
    """!Révision du dépôt Hugging Face à charger : `INSPECTOR_CLIPSTRAL_REVISION`, sinon l'épinglée."""
    return os.environ.get(REVISION_ENV) or DEFAULT_REVISION


def readable(category: str) -> str:
    """!Nom de catégorie lisible dans une phrase (`metal_nut` donne `metal nut`)."""
    return category.replace("_", " ").strip()


def prompts(category: str) -> list[str]:
    """!Les deux descriptions de la catégorie, saine puis défectueuse."""
    return [p.format(readable(category)) for p in PROMPTS]


def damaged_probability(similarities, logit_scale: float) -> float:
    """!Probabilité de la description « damaged » : softmax des similarités mises à l'échelle.
    @param similarities similarités cosinus (saine, défectueuse).
    @param logit_scale facteur multiplicatif des logits (exp de l'échelle apprise du modèle).
    @return probabilité dans [0, 1].
    @throws ValueError similarités non finies (calcul numérique dégradé, voir INSPECTOR_CLIPSTRAL_DTYPE).
    """
    s = np.asarray(similarities, dtype=np.float64).ravel()
    if s.size != 2 or not np.all(np.isfinite(s)) or not np.isfinite(logit_scale):
        raise ValueError(f"similarités invalides : {s.tolist()} (échelle {logit_scale}) ; "
                         f"essayer {DTYPE_ENV}=float32")
    z = float(logit_scale) * s
    z -= z.max()
    p = np.exp(z)
    return float(p[1] / p.sum())


def weights_bytes(dtype: str) -> int:
    """!Mémoire occupée par les poids du modèle dans ce dtype, en octets."""
    return N_PARAMS * DTYPE_BYTES[dtype]


def choose_dtype(device: str, bf16_native: bool) -> str:
    """!dtype des poids : `INSPECTOR_CLIPSTRAL_DTYPE` s'il est fixé, sinon un choix prudent.

    Sur GPU : bfloat16 si la carte le gère nativement (Ampere et plus), sinon float16 (Pascal,
    Turing). Sur CPU : bfloat16, car float32 demanderait 5 Go de RAM pour les seuls poids.
    @param device "cuda" ou "cpu".
    @param bf16_native True si le GPU calcule nativement en bfloat16.
    @throws ValueError valeur de la variable d'environnement inconnue.
    """
    forced = (os.environ.get(DTYPE_ENV) or "auto").strip().lower()
    if forced != "auto":
        if forced not in DTYPE_BYTES:
            raise ValueError(f"{DTYPE_ENV}={forced!r} : attendu auto, {', '.join(DTYPE_BYTES)}")
        return forced
    if device == "cuda":
        return "bfloat16" if bf16_native else "float16"
    return "bfloat16"


def choose_device(cuda_available: bool, free_vram: int | None, dtype: str) -> str:
    """!"cuda" si la VRAM libre suffit pour les poids et une marge, "cpu" sinon.
    @param cuda_available True si un GPU CUDA est utilisable (`torch.cuda.is_available()`).
    @param free_vram VRAM libre en octets (`torch.cuda.mem_get_info`), None si inconnue.
    @param dtype Type des poids ("bfloat16", "float16"...), qui fixe leur taille en mémoire.
    @return "cuda" ou "cpu".
    """
    if not cuda_available:
        return "cpu"
    if free_vram is not None and free_vram < weights_bytes(dtype) + VRAM_MARGIN:
        return "cpu"
    return "cuda"


def _from_pretrained(device: str, dtype: str) -> tuple[Any, Any, Any]:
    """!Charge modèle, tokenizer et préprocesseur d'images depuis le Hub (cache HF_HOME).
    @return (modèle en mode évaluation sur `device`, tokenizer, préprocesseur).
    """
    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    rev = revision()
    model = AutoModel.from_pretrained(MODEL_ID, revision=rev, trust_remote_code=True,
                                      dtype=getattr(torch, dtype))
    model = model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=rev, trust_remote_code=True)
    # Redimensionnement OpenCV (celui de l'entraînement) si cv2 est installé, torchvision sinon.
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID, revision=rev, trust_remote_code=True,
        use_cv2_resize=importlib.util.find_spec("cv2") is not None)
    return model, tokenizer, processor


class ClipstralDetector(CategoryDetector):
    """!Détection zéro-shot : image comparée à deux descriptions textuelles de la catégorie."""

    name = "clipstral"
    family = "Zero-shot"
    needs_defect_images = False

    def __init__(self) -> None:
        super().__init__()
        ## Modèle, tokenizer et préprocesseur partagés par toutes les catégories, None avant chargement.
        self._clip: dict[str, Any] | None = None

    def _setup(self) -> None:
        """Vérifie que transformers est installé ; le modèle n'est chargé qu'au premier besoin."""
        import transformers  # noqa: F401

    def vram_needed(self, category: str) -> int:
        """!VRAM libre requise pour charger le modèle sur GPU : poids et marge, tant qu'il n'est pas chargé.

        Sans cela, `_ensure_model` se replierait sur CPU (environ 160 s par requête) quand d'autres détecteurs
        gardés chargés occupent la VRAM : le cache les décharge d'abord (voir `inspector.pipeline.resident`).
        @param category catégorie MVTec (le modèle est le même pour toutes).
        @return octets requis, 0 si le modèle est déjà chargé ou si aucun GPU n'est utilisable.
        """
        if self._clip is not None or self.device != "cuda":
            return 0
        import torch

        if not torch.cuda.is_available():
            return 0
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        return weights_bytes(choose_dtype("cuda", bf16)) + VRAM_MARGIN

    def _ensure_model(self) -> dict[str, Any]:
        """Charge le modèle une fois : GPU si la VRAM libre suffit, CPU sinon (ou après un OOM)."""
        if self._clip is not None:
            return self._clip
        import torch

        cuda = self.device == "cuda" and torch.cuda.is_available()
        bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = choose_dtype("cuda" if cuda else "cpu", bf16)
        free = torch.cuda.mem_get_info()[0] if cuda else None
        device = choose_device(cuda, free, dtype)
        if cuda and device == "cpu":
            log.warning("%s : VRAM libre insuffisante (%.2f Go, %.2f Go requis), chargement sur CPU",
                        self.name, free / 1024**3, (weights_bytes(dtype) + VRAM_MARGIN) / 1024**3)
        if device == "cpu":
            dtype = choose_dtype("cpu", False)
        loaded = None
        try:
            loaded = _from_pretrained(device, dtype)
        except torch.cuda.OutOfMemoryError:
            if device != "cuda":
                raise
        if loaded is None:  # hors du bloc except : la trace ne retient plus le modèle à moitié chargé
            log.warning("%s : mémoire GPU épuisée au chargement, nouvel essai sur CPU", self.name)
            free_cuda()
            device, dtype = "cpu", choose_dtype("cpu", False)
            loaded = _from_pretrained(device, dtype)
        model, tokenizer, processor = loaded
        self.device = device  # latence : pas de synchronisation CUDA si le modèle est sur CPU
        scale = float(model.logit_scale.detach().float().exp().item())
        log.info("%s : modèle %s@%s chargé sur %s (%s, échelle %.2f)",
                 self.name, MODEL_ID, revision()[:12], device, dtype, scale)
        self._clip = {"model": model, "tokenizer": tokenizer, "processor": processor,
                      "device": device, "dtype": getattr(torch, dtype), "scale": scale}
        return self._clip

    def _load_category(self, category: str, path) -> Any:
        """Calcule une fois les embeddings des deux descriptions de la catégorie (path inutilisé)."""
        import torch

        clip = self._ensure_model()
        texts = prompts(category)
        tok = clip["tokenizer"](texts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            text = clip["model"].get_text_features(tok["input_ids"].to(clip["device"]),
                                                   tok["attention_mask"].to(clip["device"]))
        return {"prompts": texts, "text": text.float()}

    def _infer(self, state: Any, image: np.ndarray, category: str) -> tuple[float, None, list]:
        import torch
        from PIL import Image

        clip = self._clip if self._clip is not None else self._ensure_model()
        pixels = clip["processor"](Image.fromarray(np.ascontiguousarray(image)))["pixel_values"]
        pixels = [p.to(device=clip["device"], dtype=clip["dtype"]) for p in pixels]
        with torch.inference_mode():
            emb = clip["model"].get_image_features(pixels).float()
        sims = (emb @ state["text"].T)[0].cpu().numpy()
        return damaged_probability(sims, clip["scale"]), None, []

    def _release(self) -> None:
        """Oublie le modèle partagé (la VRAM est rendue par `unload`)."""
        self._clip = None
