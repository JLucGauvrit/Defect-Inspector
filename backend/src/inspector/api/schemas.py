"""Schémas JSON de l'API, et conversion depuis `Result`."""
from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel

from inspector.core.result import Result


class ModelInfo(BaseModel):
    """Détecteur disponible dans le registre."""

    ## Nom dans le registre.
    name: str
    ## Famille d'approche affichée dans l'UI.
    family: str
    ## True si l'entraînement utilise des images défectueuses.
    needs_defect_images: bool


class InferResult(BaseModel):
    """`Result` sérialisé. `heatmap_png` : PNG niveaux de gris 8 bits en base64 (0 = 0.0, 255 = 1.0)."""

    ## Score d'anomalie dans [0, 1].
    score: float
    ## Verdict au seuil du modèle.
    is_defect: bool
    ## Heatmap en PNG 8 bits base64, ou None.
    heatmap_png: str | None = None
    ## Boîtes (x1, y1, x2, y2, confiance) en pixels de l'image envoyée.
    boxes: list[tuple[float, float, float, float, float]] = []
    ## Temps d'inférence, en millisecondes.
    latency_ms: float
    ## Nom du modèle qui a produit le résultat.
    model_name: str


class PipelineResult(BaseModel):
    """Sortie de `inspector.pipeline.graph.run`."""

    ## Trace des nœuds exécutés ou sautés, dans l'ordre.
    steps: list[dict[str, Any]]
    ## Verdict final du pipeline.
    is_defect: bool
    ## Score final, selon `output_mode`.
    score: float
    ## Résultat du dernier détecteur exécuté, ou None.
    result: InferResult | None
    ## Règle de combinaison des verdicts.
    output_mode: str


class Benchmark(BaseModel):
    """Lignes de results/benchmark.json ; `message` non vide si le fichier manque ou est invalide."""

    ## Une ligne par couple (modèle, catégorie), avec ses métriques.
    rows: list[dict[str, Any]]
    ## Explication à afficher quand `rows` est vide, sinon chaîne vide.
    message: str


def encode_heatmap(heatmap: np.ndarray) -> str:
    """!Encode une heatmap HxW dans [0, 1] en PNG 8 bits.
    @param heatmap carte d'anomalie float
    @return PNG en base64
    """
    h = np.clip(np.asarray(heatmap, dtype=np.float32), 0, 1)
    buf = io.BytesIO()
    Image.fromarray((h * 255).round().astype(np.uint8)).save(buf, format="PNG")  # 2D uint8 : mode L
    return base64.b64encode(buf.getvalue()).decode("ascii")


def to_infer_result(res: Result) -> InferResult:
    """!Convertit un `Result` en réponse JSON (types numpy ramenés aux types Python).
    @param res résultat d'un détecteur.
    @return le schéma `InferResult` correspondant.
    """
    return InferResult(
        score=float(res.score),
        is_defect=bool(res.is_defect),
        heatmap_png=None if res.heatmap is None else encode_heatmap(res.heatmap),
        boxes=[tuple(float(v) for v in b) for b in res.boxes],
        latency_ms=float(res.latency_ms),
        model_name=res.model_name,
    )
