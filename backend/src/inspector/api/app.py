"""Application FastAPI. Lancement : `uvicorn inspector.api.app:app --port 8000`.

Routes :
  - GET  /health         : état et nombre de modèles (healthcheck Docker) ; 503 sans aucun modèle
  - GET  /models         : détecteurs du registre
  - GET  /categories     : catégories utilisables (découpage présent et poids d'au moins un modèle)
  - POST /infer          : image + catégorie + modèle -> résultat
  - POST /pipeline/run   : image + catégorie + graphe JSON (schéma v1) -> étapes et verdict
  - GET  /benchmark      : contenu de results/benchmark.json

Les inférences passent une par une (verrou) : un seul GPU. Chaque modèle est chargé au premier
usage puis gardé (voir `inspector.pipeline.resident`), et tous sont déchargés à l'arrêt.
"""
from __future__ import annotations

import io
import json
import logging
import os
import threading
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from inspector import benchmark, bootstrap, weights
from inspector.api.schemas import Benchmark, InferResult, ModelInfo, PipelineResult, to_infer_result
from inspector.core.registry import available, get
from inspector.data import splits
from inspector.pipeline import graph as g
from inspector.pipeline import resident

log = logging.getLogger("inspector")

## Sérialise les inférences : un seul GPU, partagé par les détecteurs gardés chargés.
_gpu_lock = threading.Lock()

## Ressources absentes signalées à l'utilisateur par un 404 : modèle inconnu, poids non entraînés, catégorie
## sans découpage. Toute autre exception (bug d'un détecteur, KeyError compris) donne un 500 journalisé.
_MISSING = (g.UnknownModelError, weights.WeightsMissingError, splits.SplitMissingError)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    """!Au démarrage, configure les journaux et remplit le registre des détecteurs (`bootstrap.setup`) ;
    à l'arrêt, décharge les détecteurs gardés chargés.

    Aucun modèle n'est chargé au démarrage : le premier appel à chaque modèle paie son chargement.
    """
    logging.basicConfig(level=logging.INFO)
    bootstrap.setup()
    log.info("Modèles disponibles : %s (au plus %d chargés à la fois)", available(),
             resident.CACHE.max_loaded)
    try:
        yield
    finally:
        resident.CACHE.clear()  # son verrou attend la fin d'une inférence en cours


## Application ASGI servie par uvicorn.
app = FastAPI(title="Defect Inspector API", version="1", lifespan=_lifespan)


def _read_image(data: bytes) -> np.ndarray:
    """!Décode une image envoyée par le client.
    @param data contenu brut du fichier (PNG, JPEG...).
    @return image HxWx3 uint8 RGB contiguë.
    @throws HTTPException 422 si le contenu n'est pas une image lisible.
    """
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(422, "Image illisible.") from exc
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def _first_line(exc: Exception) -> str:
    """!@return la première ligne du message de `exc` (ou le nom de sa classe), pour un `detail` HTTP court."""
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


@app.get("/health")
def health():
    """!État de l'API (utilisé par le healthcheck Docker).

    Hors détecteurs factices, un registre vide renvoie 503 : une API sans modèle n'est pas saine,
    et la CD ne doit pas passer au vert.
    """
    n = len(available())
    if n == 0 and os.environ.get("INSPECTOR_FAKE") != "1":
        return JSONResponse({"status": "no_models", "models": 0,
                             "detail": "Aucun modèle enregistré : lance make train."}, status_code=503)
    return {"status": "ok", "models": n}


@app.get("/models", response_model=list[ModelInfo])
def models() -> list[ModelInfo]:
    """Détecteurs du registre, dans l'ordre d'enregistrement."""
    out = []
    for name in available():
        det = get(name)
        out.append(ModelInfo(name=name, family=det.family, needs_defect_images=det.needs_defect_images))
    return out


def usable_categories() -> list[str]:
    """!Catégories qui ont un découpage et qu'au moins un modèle enregistré sait traiter.

    Un modèle sert les catégories pour lesquelles il a des poids ; un modèle sans aucun poids
    (Clipstral, détecteurs factices) ou de `weights.WEIGHTS_OPTIONAL` les sert toutes.
    """
    with_split = splits.split_categories()
    served: set[str] = set()
    for name in available():
        cats = weights.categories_with_weights(name)
        if name in weights.WEIGHTS_OPTIONAL or not cats:
            return with_split
        served.update(cats)
    return [c for c in with_split if c in served]


@app.get("/categories", response_model=list[str])
def categories() -> list[str]:
    """Catégories MVTec utilisables, triées."""
    return usable_categories()


@app.post("/infer", response_model=InferResult)
def infer(image: UploadFile = File(...), model: str = Form(...), category: str = Form(...)) -> InferResult:
    """Analyse une image avec un modèle, chargé à la première requête puis gardé en mémoire."""
    if model not in available():
        raise HTTPException(404, f"Modèle inconnu : {model!r}. Disponibles : {available()}")
    img = _read_image(image.file.read())
    try:
        with _gpu_lock:
            res = g.infer(model, img, category)
    except _MISSING as exc:
        raise HTTPException(404, _first_line(exc)) from exc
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
    except _MISSING as exc:
        raise HTTPException(404, _first_line(exc)) from exc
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
