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

    name: str
    family: str
    needs_defect_images: bool


class InferResult(BaseModel):
    """`Result` sérialisé. `heatmap_png` : PNG niveaux de gris 8 bits en base64 (0 = 0.0, 255 = 1.0)."""

    score: float
    is_defect: bool
    heatmap_png: str | None = None
    boxes: list[tuple[float, float, float, float, float]] = []
    latency_ms: float
    model_name: str


class PipelineResult(BaseModel):
    """Sortie de `inspector.pipeline.graph.run`."""

    steps: list[dict[str, Any]]
    is_defect: bool
    score: float
    result: InferResult | None
    output_mode: str


class Benchmark(BaseModel):
    """Lignes de results/benchmark.json ; `message` non vide si le fichier manque ou est invalide."""

    rows: list[dict[str, Any]]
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
    """Convertit un `Result` en réponse JSON (types numpy ramenés aux types Python)."""
    return InferResult(
        score=float(res.score),
        is_defect=bool(res.is_defect),
        heatmap_png=None if res.heatmap is None else encode_heatmap(res.heatmap),
        boxes=[tuple(float(v) for v in b) for b in res.boxes],
        latency_ms=float(res.latency_ms),
        model_name=res.model_name,
    )
