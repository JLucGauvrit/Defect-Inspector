"""Application FastAPI. Lancement : `uvicorn inspector.api.app:app --port 8000`.

Routes :
  - GET  /health         : état et nombre de modèles (healthcheck Docker)
  - GET  /models         : détecteurs du registre
  - POST /infer          : image + catégorie + modèle -> résultat
  - POST /pipeline/run   : image + catégorie + graphe JSON (schéma v1) -> étapes et verdict
  - GET  /benchmark      : contenu de results/benchmark.json

Les inférences passent une par une (verrou) : un seul GPU, et chaque modèle est
chargé puis déchargé.
"""
from __future__ import annotations

import io
import json
import logging
import threading
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from inspector import benchmark, bootstrap
from inspector.api.schemas import Benchmark, InferResult, ModelInfo, PipelineResult, to_infer_result
from inspector.core.registry import available, get
from inspector.pipeline import graph as g

log = logging.getLogger("inspector")

_gpu_lock = threading.Lock()


@asynccontextmanager
async def _lifespan(_: FastAPI):
    logging.basicConfig(level=logging.INFO)
    bootstrap.setup()
    log.info("Modèles disponibles : %s", available())
    yield


## Application ASGI servie par uvicorn.
app = FastAPI(title="Defect Inspector API", version="1", lifespan=_lifespan)


def _read_image(data: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(422, "Image illisible.") from exc
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def _first_line(exc: Exception) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


@app.get("/health")
def health() -> dict:
    """État de l'API (utilisé par le healthcheck Docker)."""
    return {"status": "ok", "models": len(available())}


@app.get("/models", response_model=list[ModelInfo])
def models() -> list[ModelInfo]:
    """Détecteurs du registre, dans l'ordre d'enregistrement."""
    out = []
    for name in available():
        det = get(name)
        out.append(ModelInfo(name=name, family=det.family, needs_defect_images=det.needs_defect_images))
    return out


@app.post("/infer", response_model=InferResult)
def infer(image: UploadFile = File(...), model: str = Form(...), category: str = Form(...)) -> InferResult:
    """Analyse une image avec un modèle : chargement, prédiction, déchargement."""
    if model not in available():
        raise HTTPException(404, f"Modèle inconnu : {model!r}. Disponibles : {available()}")
    img = _read_image(image.file.read())
    try:
        with _gpu_lock:
            res = g.infer(model, img, category)
    except Exception as exc:
        log.exception("Inférence %s échouée", model)
        raise HTTPException(500, _first_line(exc)) from exc
    return to_infer_result(res)


@app.post("/pipeline/run", response_model=PipelineResult)
def pipeline_run(image: UploadFile = File(...), category: str = Form(...),
                 graph: str = Form(...)) -> PipelineResult:
    """Exécute un graphe de pipeline (schéma v1, voir `inspector.pipeline.graph`)."""
    try:
        spec = json.loads(graph)
    except json.JSONDecodeError as exc:
        raise HTTPException(422, "Graphe : JSON invalide.") from exc
    img = _read_image(image.file.read())
    try:
        with _gpu_lock:
            r = g.run(spec, img, category)
    except g.GraphError as exc:
        raise HTTPException(422, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, exc.args[0] if exc.args else "Modèle inconnu.") from exc
    except Exception as exc:
        log.exception("Pipeline échoué")
        raise HTTPException(500, _first_line(exc)) from exc
    return PipelineResult(steps=r["steps"], is_defect=r["is_defect"], score=r["score"],
                          result=to_infer_result(r["result"]) if r["result"] else None,
                          output_mode=r["output_mode"])


@app.get("/benchmark", response_model=Benchmark)
def get_benchmark() -> Benchmark:
    """Lignes de results/benchmark.json, ou message expliquant leur absence."""
    rows, message = benchmark.load_rows()
    return Benchmark(rows=rows, message=message)
