"""!Entraînement de PatchCore pour une catégorie (appelé par `scripts/train.py`).

Étapes, sans l'`Engine` ni les datamodules d'anomalib (ceux-ci tirent val du test MVTec, holdout
compris) : les listes d'images viennent de `inspector.data.splits` et sont vérifiées par
`assert_no_holdout`.

1. Banque : caractéristiques des patchs de `train/good` (réseau pré-entraîné, gelé), rangées en
   mémoire centrale en float16 au fil des lots, puis réduites par coreset glouton (k-center) à
   `INSPECTOR_PATCHCORE_CORESET` (défaut 0.1) des patchs.
2. Val : scores et cartes bruts, bornes de normalisation (min et max sur val), seuil F1 maximal
   sur les scores normalisés, AUROC image et pixel.
3. `patchcore.pt` (state_dict complet, bornes), puis meta.json en dernier.

Mémoire : la VRAM ne garde que le réseau, un lot et les projections du coreset (128 dimensions par
patch, environ 170 Mo pour 320 images) ; la banque complète (1024 patchs de 1536 dimensions par
image, environ 3 Mo par image en float16) reste en mémoire centrale. Baisser la taille de lot si
l'extraction manque de VRAM, baisser `INSPECTOR_PATCHCORE_CORESET` pour une banque plus petite
(inférence plus rapide, un peu moins précise).
"""
from __future__ import annotations

import logging
import math
import os
from importlib import metadata
from pathlib import Path

import numpy as np

from inspector import calibration, weights
from inspector.data import splits
from inspector.detectors import patchcore

log = logging.getLogger("inspector")

## Nom du modèle (registre et dossier de poids).
NAME = "patchcore"
## Variable d'environnement de la proportion de patchs gardés dans la banque.
CORESET_ENV = "INSPECTOR_PATCHCORE_CORESET"
## Proportion par défaut (article PatchCore et anomalib).
DEFAULT_CORESET_RATIO = 0.1
## Dimension des projections aléatoires utilisées par le coreset glouton.
PROJECTION_DIM = 128
## Graine du coreset (projection et premier centre) : entraînement reproductible.
SEED = 0


def coreset_ratio() -> float:
    """!Proportion de patchs gardés, lue dans `INSPECTOR_PATCHCORE_CORESET`.
    @throws ValueError valeur hors de ]0, 1].
    """
    raw = os.environ.get(CORESET_ENV, "").strip()
    r = float(raw) if raw else DEFAULT_CORESET_RATIO
    if not 0.0 < r <= 1.0:
        raise ValueError(f"{CORESET_ENV} doit être dans ]0, 1], reçu {raw!r}")
    return r


def auroc(scores, labels) -> float | None:
    """!Aire sous la courbe ROC (statistique de Mann-Whitney, ex aequo comptés pour moitié).
    @param scores scores, plus haut = plus anormal.
    @param labels 1 (ou True) pour la classe positive.
    @return AUROC, None si l'une des deux classes est absente.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if not n_pos or not n_neg:
        return None
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _batches(paths: list, size: int):
    """!Découpe `paths` en lots successifs d'au plus `size` éléments (générateur)."""
    for i in range(0, len(paths), size):
        yield paths[i:i + size]


def _tensor(paths, size: int, device):
    """!Charge et prétraite un lot d'images.
    @param paths chemins des images.
    @param size côté de l'image carrée en entrée du réseau.
    @param device périphérique torch.
    @return tenseur (N, 3, size, size) sur `device`.
    """
    import torch

    x = np.stack([patchcore.preprocess(patchcore.load_image(p), size) for p in paths])
    return torch.from_numpy(x).to(device)


def extract_embeddings(model, paths: list[Path], batch_size: int, image_size: int, device):
    """!Caractéristiques des patchs des images saines, rangées en mémoire centrale (float16).
    @param model `PatchcoreModel` en mode entraînement (son passage avant rend les patchs).
    @return tenseur CPU (images x patchs, dimension) float16.
    """
    import torch

    model.train()
    out = None
    row = 0
    with torch.no_grad():
        for batch in _batches(paths, batch_size):
            emb = model(_tensor(batch, image_size, device))
            model.embedding_store.clear()  # la banque complète reste hors du GPU
            if out is None:
                per_image = emb.shape[0] // len(batch)
                out = torch.empty((per_image * len(paths), emb.shape[1]), dtype=torch.float16)
            out[row:row + emb.shape[0]] = emb.to("cpu", torch.float16)
            row += emb.shape[0]
            del emb
    return out


def coreset_indices(embeddings, ratio: float, device, *, seed: int = SEED, chunk: int = 16384):
    """!Coreset glouton k-center (article PatchCore) sur des projections aléatoires.

    Chaque étape ajoute le patch le plus éloigné des centres déjà choisis. Les distances sont
    calculées sur une projection gaussienne à `PROJECTION_DIM` dimensions, posée sur `device`
    (la banque complète reste en mémoire centrale).

    @param embeddings tenseur CPU (n, d).
    @param ratio proportion de patchs gardés, dans ]0, 1].
    @return indices (tenseur int64 CPU) des `max(1, int(n * ratio))` patchs gardés, sans doublon.
    """
    import torch

    n, d = embeddings.shape
    k = max(1, int(n * ratio))
    if k >= n:
        return torch.arange(n)
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(d, PROJECTION_DIM, generator=g) / math.sqrt(PROJECTION_DIM) if d > PROJECTION_DIM else None
    feats = torch.empty((n, proj.shape[1] if proj is not None else d), dtype=torch.float32, device=device)
    for i in range(0, n, chunk):
        part = embeddings[i:i + chunk].float()
        feats[i:i + chunk] = (part @ proj if proj is not None else part).to(device)
    sq = (feats * feats).sum(1)
    min_d = torch.full((n,), float("inf"), device=device)
    idx = torch.randint(n, (1,), generator=g).to(device)[0]
    selected = [idx]
    for _ in range(k - 1):
        dist = (sq - 2.0 * (feats @ feats[idx]) + sq[idx]).clamp_min_(0.0)
        min_d = torch.minimum(min_d, dist)
        min_d[idx] = -1.0  # déjà choisi : jamais repris
        idx = torch.argmax(min_d)
        selected.append(idx)
    return torch.stack(selected).cpu()


def score_images(model, paths: list[Path], batch_size: int, image_size: int, device):
    """!Scores et cartes d'anomalie bruts (distances) de `model`, en mode évaluation.
    @return (scores float64 (n,), cartes float32 (n, image_size, image_size)).
    """
    import torch

    model.eval()
    scores, maps = [], []
    with torch.inference_mode():
        for batch in _batches(paths, batch_size):
            out = model(_tensor(batch, image_size, device))
            scores.append(out.pred_score.reshape(-1).float().cpu().numpy())
            maps.append(out.anomaly_map.reshape(len(batch), *out.anomaly_map.shape[-2:]).float().cpu().numpy())
    return np.concatenate(scores).astype(np.float64), np.concatenate(maps)


def _masks(items, size: int) -> np.ndarray | None:
    """Masques de vérité terrain de val à la taille des cartes, None si un masque manque."""
    from PIL import Image

    out = np.zeros((len(items), size, size), dtype=bool)
    for i, it in enumerate(items):
        if it.mask is None:
            continue
        if not it.mask.is_file():
            log.warning("patchcore : masque absent (%s), AUROC pixel non calculée", it.mask)
            return None
        with Image.open(it.mask) as m:
            out[i] = np.asarray(m.convert("L").resize((size, size), Image.NEAREST)) > 127
    return out


def _library_version() -> str | None:
    """!@return la version installée d'anomalib (écrite dans meta.json), ou None."""
    try:
        return metadata.version("anomalib")
    except metadata.PackageNotFoundError:
        return None


def train(category: str, batch_size: int) -> Path:
    """!Entraîne PatchCore pour une catégorie et écrit ses poids.
    @param category catégorie MVTec avec découpage et données préparées.
    @param batch_size images par lot (extraction et évaluation).
    @return dossier des poids (contient patchcore.pt et meta.json).
    @throws HoldoutLeakError une image du holdout dans train ou val.
    @throws ValueError données absentes ou val sans image défectueuse.
    """
    ratio = coreset_ratio()
    train_paths = splits.train_images(category)
    val = splits.items(category, "val")
    val_paths = [it.path for it in val]
    if not train_paths or not val:
        raise ValueError(f"{category} : train/good ou val vide, lance make data")
    splits.assert_no_holdout(train_paths, category)
    splits.assert_no_holdout(val_paths, category)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    size = int(patchcore.IMAGE_SIZE)
    model = patchcore.build_model(pre_trained=True).to(device)

    log.info("patchcore/%s : extraction de %d images saines", category, len(train_paths))
    embeddings = extract_embeddings(model, train_paths, batch_size, size, device)
    idx = coreset_indices(embeddings, ratio, device)
    model.memory_bank = embeddings[idx].float().to(device)
    log.info("patchcore/%s : banque de %d patchs sur %d", category, len(idx), embeddings.shape[0])
    del embeddings
    if device == "cuda":
        torch.cuda.empty_cache()

    raw, maps = score_images(model, val_paths, batch_size, size, device)
    labels = np.array([it.is_defect for it in val])
    norm = {"image_min": float(raw.min()), "image_max": float(raw.max()),
            "pixel_min": float(maps.min()), "pixel_max": float(maps.max())}
    scores = patchcore.normalize(raw, norm["image_min"], norm["image_max"])
    threshold, f1 = calibration.best_f1_threshold(scores, labels)
    masks = _masks(val, maps.shape[-1])
    metrics = {"f1": f1, "auroc_image": auroc(raw, labels),
               "auroc_pixel": None if masks is None else auroc(maps, masks)}

    out = weights.model_dir(NAME, category)
    out.mkdir(parents=True, exist_ok=True)
    (out / weights.META).unlink(missing_ok=True)  # dossier incomplet tant que meta.json manque
    ckpt = {"backbone": patchcore.BACKBONE, "layers": list(patchcore.LAYERS),
            "num_neighbors": patchcore.NUM_NEIGHBORS, "image_size": size, "normalization": norm,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    tmp = out / (patchcore.CHECKPOINT + ".part")
    torch.save(ckpt, tmp)
    os.replace(tmp, out / patchcore.CHECKPOINT)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    weights.write_meta(NAME, category, library="anomalib", library_version=_library_version(),
                       threshold=threshold, val_metrics=metrics,
                       extra={"backbone": patchcore.BACKBONE, "layers": list(patchcore.LAYERS),
                              "image_size": size, "coreset_ratio": ratio, "memory_bank_size": int(len(idx)),
                              "train_images": len(train_paths), "val_images": len(val),
                              "normalization": norm})
    return out
