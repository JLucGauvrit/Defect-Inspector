"""Tests du client HTTP de l'API, sur un transport httpx simulé (aucun réseau)."""
import base64
import io
import json

import httpx
import numpy as np
import pytest
from PIL import Image

from app.client import ApiClient, ApiError
from app.tabs.pipeline import linear_graph

IMG = np.zeros((8, 8, 3), dtype=np.uint8)


def heat_png() -> str:
    """Heatmap 2x2 en PNG 8 bits base64, comme celle renvoyée par l'API."""
    buf = io.BytesIO()
    Image.fromarray(np.array([[0, 255], [128, 64]], dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


RESULT = {"score": 0.7, "is_defect": True, "heatmap_png": heat_png(),
          "boxes": [[1, 2, 3, 4, 0.9]], "latency_ms": 12.0, "model_name": "m"}


def client(handler) -> ApiClient:
    """Client dont chaque requête est servie par `handler` au lieu du réseau."""
    return ApiClient("http://api", transport=httpx.MockTransport(handler))


def test_infer_decodes_result():
    """infer envoie le modèle en multipart et décode heatmap (dans [0, 1]) et boîtes."""
    seen = {}

    def handler(req: httpx.Request):
        seen["path"] = req.url.path
        seen["body"] = req.read()
        return httpx.Response(200, json=RESULT)

    res = client(handler).infer(IMG, "m", "bottle")
    assert seen["path"] == "/infer" and b'name="model"' in seen["body"]
    assert res.heatmap.shape == (2, 2) and res.heatmap.max() == 1.0
    assert res.boxes == [(1, 2, 3, 4, 0.9)] and res.is_defect


def test_pipeline_sends_graph_and_decodes_result():
    """run_pipeline envoie le graphe en JSON et convertit `result` en `Result`."""
    graph = linear_graph("a", 0.5, "b", "verdict+heatmap")

    def handler(req: httpx.Request):
        assert json.dumps(graph).encode() in req.read()
        return httpx.Response(200, json={"steps": [], "is_defect": True, "score": 0.7,
                                         "result": RESULT, "output_mode": "verdict+heatmap"})

    r = client(handler).run_pipeline(graph, IMG, "bottle")
    assert r["result"].model_name == "m"


def test_linear_graph_shape():
    """Sans classifieur, le graphe linéaire a trois nœuds (entrée, détecteur, sortie) et deux arêtes."""
    g = linear_graph("a", 0.5)
    assert g["version"] == 1 and [n["type"] for n in g["nodes"]] == ["input", "detector", "output"]
    assert len(g["edges"]) == 2


def test_api_error_detail_is_shown():
    """Une erreur de l'API devient ApiError, avec le `detail` en message et le code HTTP."""
    resp = httpx.Response(422, json={"detail": "Le graphe contient un cycle."})
    with pytest.raises(ApiError, match="cycle") as exc:
        client(lambda req: resp).run_pipeline({}, IMG, "bottle")
    assert exc.value.status == 422


def test_unreachable_api():
    """API injoignable : ApiError « injoignable »."""
    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError, match="injoignable"):
        client(handler).models()


def test_categories():
    """categories interroge GET /categories et renvoie la liste."""
    def handler(req: httpx.Request):
        assert req.url.path == "/categories"
        return httpx.Response(200, json=["carpet", "screw"])

    assert client(handler).categories() == ["carpet", "screw"]


def test_category_names_empty_when_api_down(monkeypatch):
    """category_names renvoie une liste vide si l'API ne répond pas : l'UI démarre quand même."""
    from app import client as c

    def down(req: httpx.Request):
        raise httpx.ConnectError("refusé")

    monkeypatch.setattr(c, "api", lambda: client(down))
    assert c.category_names() == []
