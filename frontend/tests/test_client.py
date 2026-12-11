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
    buf = io.BytesIO()
    Image.fromarray(np.array([[0, 255], [128, 64]], dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


RESULT = {"score": 0.7, "is_defect": True, "heatmap_png": heat_png(),
          "boxes": [[1, 2, 3, 4, 0.9]], "latency_ms": 12.0, "model_name": "m"}


def client(handler) -> ApiClient:
    return ApiClient("http://api", transport=httpx.MockTransport(handler))


def test_infer_decodes_result():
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
    graph = linear_graph("a", 0.5, "b", "verdict+heatmap")

    def handler(req: httpx.Request):
        assert json.dumps(graph).encode() in req.read()
        return httpx.Response(200, json={"steps": [], "is_defect": True, "score": 0.7,
                                         "result": RESULT, "output_mode": "verdict+heatmap"})

    r = client(handler).run_pipeline(graph, IMG, "bottle")
    assert r["result"].model_name == "m"


def test_linear_graph_shape():
    g = linear_graph("a", 0.5)
    assert g["version"] == 1 and [n["type"] for n in g["nodes"]] == ["input", "detector", "output"]
    assert len(g["edges"]) == 2


def test_api_error_detail_is_shown():
    resp = httpx.Response(422, json={"detail": "Le graphe contient un cycle."})
    with pytest.raises(ApiError, match="cycle") as exc:
        client(lambda req: resp).run_pipeline({}, IMG, "bottle")
    assert exc.value.status == 422


def test_unreachable_api():
    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError, match="injoignable"):
        client(handler).models()


def test_categories():
    def handler(req: httpx.Request):
        assert req.url.path == "/categories"
        return httpx.Response(200, json=["carpet", "screw"])

    assert client(handler).categories() == ["carpet", "screw"]


def test_category_names_empty_when_api_down(monkeypatch):
    from app import client as c

    def down(req: httpx.Request):
        raise httpx.ConnectError("refusé")

    monkeypatch.setattr(c, "api", lambda: client(down))
    assert c.category_names() == []
