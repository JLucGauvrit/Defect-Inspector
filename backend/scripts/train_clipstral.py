"""!Calibration de Clipstral (zéro-shot) : aucun poids appris, seulement le seuil de décision.

Le détecteur note chaque image de val (jamais le holdout, vérifié par `assert_no_holdout`) comme en
production, une image à la fois ; le seuil retenu maximise le F1 sur val. Seul meta.json est écrit,
avec la révision du modèle Hugging Face utilisée.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from inspector import calibration, weights
from inspector.data import splits
from inspector.detectors import clipstral


def auroc(scores, labels) -> float | None:
    """!Aire sous la courbe ROC (statistique de Mann-Whitney, ex aequo comptés pour moitié).
    @return AUROC, None s'il manque des images saines ou défectueuses.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(bool)
    pos, neg = s[y], s[~y]
    if not pos.size or not neg.size:
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (pos.size * neg.size))


def _library_version() -> str | None:
    try:
        return version("transformers")
    except PackageNotFoundError:
        return None


def train(category: str, batch_size: int) -> Path:
    """!Calibre le seuil de Clipstral pour une catégorie et écrit meta.json.
    @param category catégorie MVTec avec un découpage.
    @param batch_size ignoré : les images sont notées une à une, comme en production.
    @return dossier des poids (qui ne contient que meta.json).
    @throws HoldoutLeakError une image du holdout figure dans val (découpage corrompu).
    @throws ValueError val vide ou sans image défectueuse.
    """
    items = splits.items(category, "val")
    paths = [it.path for it in items]
    if not paths:
        raise ValueError(f"{category} : val vide, calibration impossible")
    splits.assert_no_holdout(paths, category)
    labels = [it.is_defect for it in items]

    from PIL import Image

    det = clipstral.ClipstralDetector()
    det.load()
    try:
        scores = []
        for p in paths:
            with Image.open(p) as im:
                scores.append(det.predict(np.asarray(im.convert("RGB")), category).score)
        device, dtype = det.device, str(det._clip["dtype"]).removeprefix("torch.")
    finally:
        det.unload()

    threshold, f1 = calibration.best_f1_threshold(scores, labels)
    s, y = np.asarray(scores), np.asarray(labels, dtype=bool)
    pred = s >= threshold
    tp = int(np.sum(pred & y))
    metrics = {"f1": f1,
               "precision": tp / int(pred.sum()) if pred.any() else None,
               "recall": tp / int(y.sum()),
               "auroc_image": auroc(s, y)}
    weights.write_meta(clipstral.ClipstralDetector.name, category, library="transformers",
                       library_version=_library_version(), threshold=threshold, val_metrics=metrics,
                       extra={"hf_model": clipstral.MODEL_ID, "revision": clipstral.revision(),
                              "prompts": clipstral.prompts(category), "device": device, "dtype": dtype,
                              "n_val": len(paths)})
    return weights.model_dir(clipstral.ClipstralDetector.name, category)
