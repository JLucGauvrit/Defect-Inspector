"""Client HTTP de l'API d'inférence : seul lien entre l'interface et les modèles.

L'URL vient de `INSPECTOR_API_URL` (http://api:8000 dans Docker Compose).
"""
from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import httpx
import numpy as np
from PIL import Image

## Chargement d'un modèle réel + téléchargement éventuel des poids : lecture longue.
TIMEOUT = httpx.Timeout(600.0, connect=5.0)


class ApiError(Exception):
    """Erreur renvoyée par l'API, ou API injoignable. Le message est destiné à l'écran."""

    def __init__(self, message: str, status: int | None = None) -> None:
        """!
        @param message texte affiché à l'utilisateur (`detail` de l'API ou cause de l'échec réseau).
        @param status code HTTP, ou None si l'API n'a pas répondu.
        """
        super().__init__(message)
        ## Code HTTP, ou None si l'API n'a pas répondu.
        self.status = status


@dataclass
class Result:
    """Résultat d'une inspection, tel que décodé depuis l'API.

    score: score d'anomalie normalisé dans [0, 1].
    is_defect: verdict du détecteur à son seuil par défaut.
    heatmap: carte d'anomalie HxW float dans [0, 1], ou None.
    boxes: liste de (x1, y1, x2, y2, confiance) en pixels de l'image d'entrée.
    """

    ## Score d'anomalie normalisé dans [0, 1].
    score: float
    ## Verdict du détecteur à son seuil par défaut.
    is_defect: bool
    ## Carte d'anomalie HxW float dans [0, 1], décodée du PNG, ou None.
    heatmap: np.ndarray | None = None
    ## Boîtes (x1, y1, x2, y2, confiance) en pixels de l'image d'entrée.
    boxes: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    ## Temps d'inférence mesuré par l'API, en millisecondes.
    latency_ms: float = 0.0
    ## Nom du modèle qui a produit le résultat.
    model_name: str = ""


@dataclass
class ModelInfo:
    """Détecteur disponible côté API."""

    ## Nom dans le registre de l'API.
    name: str
    ## Famille d'approche.
    family: str
    ## True si l'entraînement utilise des images défectueuses.
    needs_defect_images: bool


def _png(image: np.ndarray) -> bytes:
    """!@return l'image HxWx3 uint8 encodée en PNG, pour l'envoi multipart."""
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


def _result(body: dict[str, Any]) -> Result:
    """!Convertit une réponse JSON de l'API en `Result`.
    @param body objet `InferResult` (heatmap en PNG 8 bits base64).
    @return le résultat, heatmap ramenée en float dans [0, 1].
    """
    heat = None
    if body.get("heatmap_png"):
        img = Image.open(io.BytesIO(base64.b64decode(body["heatmap_png"])))
        heat = np.asarray(img, dtype=np.float32) / 255.0
    return Result(score=body["score"], is_defect=body["is_defect"], heatmap=heat,
                  boxes=[tuple(b) for b in body.get("boxes", [])],
                  latency_ms=body.get("latency_ms", 0.0), model_name=body.get("model_name", ""))


class ApiClient:
    """Appels à l'API. `transport` permet de la simuler dans les tests."""

    def __init__(self, base_url: str, transport: httpx.BaseTransport | None = None) -> None:
        """!
        @param base_url URL de l'API, par exemple http://api:8000.
        @param transport transport httpx de remplacement (tests), ou None pour le réseau.
        """
        ## Client HTTP réutilisé pour tous les appels.
        self._http = httpx.Client(base_url=base_url, timeout=TIMEOUT, transport=transport)

    def _call(self, method: str, path: str, **kw) -> Any:
        """!Envoie une requête et décode la réponse JSON.
        @param method méthode HTTP.
        @param path chemin de la route, par exemple /infer.
        @param kw arguments transmis à `httpx.Client.request` (files, data...).
        @return le corps JSON décodé.
        @throws ApiError si l'API est injoignable ou répond une erreur (message tiré de `detail`).
        """
        try:
            r = self._http.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise ApiError(f"API injoignable ({type(exc).__name__})") from exc
        if r.is_error:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            if not isinstance(detail, str):  # erreurs de validation FastAPI : liste
                detail = json.dumps(detail, ensure_ascii=False)
            raise ApiError(detail or f"HTTP {r.status_code}", r.status_code)
        return r.json()

    def models(self) -> list[ModelInfo]:
        """Détecteurs disponibles, dans l'ordre du registre."""
        return [ModelInfo(**m) for m in self._call("GET", "/models")]

    def infer(self, image: np.ndarray, model: str, category: str) -> Result:
        """Analyse une image HxWx3 uint8 avec un modèle."""
        return _result(self._call("POST", "/infer", files={"image": ("image.png", _png(image), "image/png")},
                                  data={"model": model, "category": category}))

    def run_pipeline(self, graph: dict, image: np.ndarray, category: str) -> dict[str, Any]:
        """Exécute un graphe (schéma v1). `result` est un `Result` ou None."""
        body = self._call("POST", "/pipeline/run",
                          files={"image": ("image.png", _png(image), "image/png")},
                          data={"category": category, "graph": json.dumps(graph)})
        body["result"] = _result(body["result"]) if body.get("result") else None
        return body

    def categories(self) -> list[str]:
        """Catégories MVTec utilisables (découpage présent et poids d'au moins un modèle)."""
        return list(self._call("GET", "/categories"))

    def benchmark(self) -> tuple[list[dict], str]:
        """(lignes, message) de results/benchmark.json ; message vide si tout va bien."""
        body = self._call("GET", "/benchmark")
        return body["rows"], body["message"]


@lru_cache(maxsize=1)
def api() -> ApiClient:
    """Client partagé, configuré par `INSPECTOR_API_URL`."""
    return ApiClient(os.environ.get("INSPECTOR_API_URL", "http://127.0.0.1:8000"))


def model_names() -> list[str]:
    """Noms des modèles, ou liste vide si l'API ne répond pas (l'interface démarre quand même)."""
    try:
        return [m.name for m in api().models()]
    except ApiError:
        return []


def category_names() -> list[str]:
    """Catégories utilisables, ou liste vide si l'API ne répond pas (l'interface démarre quand même)."""
    try:
        return api().categories()
    except ApiError:
        return []
