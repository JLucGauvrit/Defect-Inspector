"""Tests des routes de l'API (TestClient FastAPI) avec les détecteurs factices."""
import base64
import io
import json
import os

import numpy as np
import pytest
from PIL import Image

os.environ["INSPECTOR_FAKE"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from inspector.api.app import app  # noqa: E402
from inspector.core import registry  # noqa: E402

from test_core import chain  # noqa: E402


@pytest.fixture(scope="module")
def client():
    """Client de test de l'API, registre vidé avant le démarrage (le lifespan réenregistre les factices)."""
    registry._FACTORIES.clear()  # le démarrage de l'API réenregistre les factices
    with TestClient(app) as c:
        yield c


def png(shape=(48, 64, 3)) -> bytes:
    """Image aléatoire reproductible, encodée en PNG, à envoyer à l'API."""
    img = np.random.default_rng(1).integers(0, 255, shape, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    """/health répond 200 et compte les quatre détecteurs factices."""
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["models"] == 4


def test_models(client):
    """/models suit l'ordre du registre et expose nom, famille et besoin d'images défectueuses."""
    models = client.get("/models").json()
    assert [m["name"] for m in models][:1] == ["fake-statistique"]
    assert {"name", "family", "needs_defect_images"} <= set(models[0])


def test_infer_returns_decodable_heatmap(client):
    """/infer renvoie un score dans [0, 1] et une heatmap PNG en niveaux de gris décodable."""
    r = client.post("/infer", files={"image": ("x.png", png(), "image/png")},
                    data={"model": "fake-statistique", "category": "bottle"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["score"] <= 1 and body["model_name"] == "fake-statistique"
    heat = Image.open(io.BytesIO(base64.b64decode(body["heatmap_png"])))
    assert heat.mode == "L" and heat.size == (64, 64)


def test_infer_boxes_in_image_pixels(client):
    """Un détecteur à boîtes ne renvoie pas de heatmap, et chaque boîte a cinq valeurs."""
    r = client.post("/infer", files={"image": ("x.png", png(), "image/png")},
                    data={"model": "fake-detection", "category": "bottle"})
    body = r.json()
    assert body["heatmap_png"] is None
    assert all(len(b) == 5 for b in body["boxes"])


def test_infer_unknown_model(client):
    """Modèle inconnu : 404 dont le message cite le nom demandé."""
    r = client.post("/infer", files={"image": ("x.png", png(), "image/png")},
                    data={"model": "absent", "category": "bottle"})
    assert r.status_code == 404 and "absent" in r.json()["detail"]


def test_infer_unreadable_image(client):
    """Fichier qui n'est pas une image : 422 « Image illisible. »"""
    r = client.post("/infer", files={"image": ("x.png", b"pas une image", "image/png")},
                    data={"model": "fake-statistique", "category": "bottle"})
    assert r.status_code == 422 and r.json()["detail"] == "Image illisible."


def test_pipeline_run(client):
    """Détecteur KO puis classifieur : deux étapes, et le résultat final vient du classifieur."""
    graph = chain("fake-statistique", 0.0, "fake-detection")  # seuil 0 : toujours KO
    r = client.post("/pipeline/run", files={"image": ("x.png", png(), "image/png")},
                    data={"category": "bottle", "graph": json.dumps(graph)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["is_defect"] and len(body["steps"]) == 2
    assert body["result"]["model_name"] == "fake-detection"


def test_pipeline_invalid_graph(client):
    """Graphe avec un cycle : 422 avec « cycle » dans le message."""
    graph = chain("fake-statistique", 0.5)
    graph["edges"].append({"source": "out", "target": "in"})
    r = client.post("/pipeline/run", files={"image": ("x.png", png(), "image/png")},
                    data={"category": "bottle", "graph": json.dumps(graph)})
    assert r.status_code == 422 and "cycle" in r.json()["detail"]


def test_pipeline_unknown_model(client):
    """Graphe qui cite un modèle inconnu : 404."""
    r = client.post("/pipeline/run", files={"image": ("x.png", png(), "image/png")},
                    data={"category": "bottle", "graph": json.dumps(chain("absent", 0.5))})
    assert r.status_code == 404


def test_benchmark_missing(client, monkeypatch, tmp_path):
    """/benchmark sans fichier : aucune ligne et un message « introuvable »."""
    monkeypatch.setenv("INSPECTOR_BENCHMARK_PATH", str(tmp_path / "absent.json"))
    body = client.get("/benchmark").json()
    assert body["rows"] == [] and "introuvable" in body["message"]


def test_health_503_without_models(client, monkeypatch):
    """Hors factices, une API sans modèle n'est pas saine : la CD ne passe pas au vert."""
    monkeypatch.setenv("INSPECTOR_FAKE", "0")
    monkeypatch.setattr(registry, "_FACTORIES", {})
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["models"] == 0 and "make train" in r.json()["detail"]


def test_health_ok_with_fakes_even_without_weights(client):
    """Avec les factices, /health répond 200 même sans aucun poids."""
    assert client.get("/health").status_code == 200


def test_categories_fake_lists_all_splits(client):
    """Les factices n'ont pas de poids : toutes les catégories découpées sont utilisables."""
    assert {"metal_nut", "screw", "carpet"} <= set(client.get("/categories").json())


def test_categories_need_weights(client, monkeypatch, tmp_path):
    """/categories ne garde que les catégories découpées où un modèle a des poids, sauf modèle sans poids."""
    from inspector import weights

    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "_FACTORIES", {"patchcore": object})
    weights.write_meta("patchcore", "screw", library="t", library_version=None, threshold=0.5, val_metrics={})
    weights.write_meta("patchcore", "bottle", library="t", library_version=None, threshold=0.5,
                       val_metrics={})  # poids sans découpage : ignorés
    assert client.get("/categories").json() == ["screw"]
    monkeypatch.setitem(registry._FACTORIES, "clipstral", object)  # sans poids : toutes les catégories
    assert "carpet" in client.get("/categories").json()


def test_infer_missing_weights_is_clear(client, monkeypatch, tmp_path):
    """Poids absents : 404 avec un message qui indique de lancer make train."""
    from inspector.detectors.base import CategoryDetector

    class NoWeights(CategoryDetector):
        name, family = "patchcore", "Banque de mémoire"

    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setitem(registry._FACTORIES, "patchcore", NoWeights)
    r = client.post("/infer", files={"image": ("x.png", png(), "image/png")},
                    data={"model": "patchcore", "category": "screw"})
    assert r.status_code == 404
    assert r.json()["detail"] == "Poids absents pour patchcore/screw : lance make train"


def test_infer_detector_bug_is_500_not_404(client, monkeypatch):
    """Une erreur interne du détecteur (IndexError, KeyError) n'est pas déguisée en ressource absente."""
    from inspector.detectors.base import CategoryDetector

    class Buggy(CategoryDetector):
        name, family = "clipstral", "Zero-shot"

        def _load_category(self, category, path):
            return None

        def _infer(self, state, image, category):
            return [][0]

    monkeypatch.setitem(registry._FACTORIES, "clipstral", Buggy)
    r = client.post("/infer", files={"image": ("x.png", png(), "image/png")},
                    data={"model": "clipstral", "category": "screw"})
    assert r.status_code == 500


def test_infer_unknown_category_is_404(client, monkeypatch):
    """Catégorie sans découpage : 404 avec un message qui indique de lancer make data."""
    from inspector.detectors.base import CategoryDetector

    monkeypatch.setitem(registry._FACTORIES, "clipstral", type("C", (CategoryDetector,), {"name": "clipstral"}))
    r = client.post("/infer", files={"image": ("x.png", png(), "image/png")},
                    data={"model": "clipstral", "category": "bottle"})
    assert r.status_code == 404 and "make data" in r.json()["detail"]


class _KeyErrorDetector:
    """Détecteur dont l'inférence lève un KeyError interne (bug, pas une ressource absente)."""

    name, family, needs_defect_images = "buggy", "Test", False

    def load(self):
        """Rien à charger."""

    def unload(self):
        """Rien à libérer."""

    def predict(self, image, category):
        """Lève toujours KeyError."""
        return {}["absent"]


def test_pipeline_detector_keyerror_is_500(client, monkeypatch):
    """Un KeyError interne au détecteur donne un 500, pas un 404 « ressource absente »."""
    monkeypatch.setitem(registry._FACTORIES, "buggy", _KeyErrorDetector)
    r = client.post("/pipeline/run", files={"image": ("x.png", png(), "image/png")},
                    data={"category": "bottle", "graph": json.dumps(chain("buggy", 0.5))})
    assert r.status_code == 500


def test_pipeline_unknown_classifier_checked_before_inference(client, monkeypatch):
    """Un classifieur inconnu est refusé (404) avant qu'aucun détecteur ne tourne."""
    monkeypatch.setitem(registry._FACTORIES, "buggy", _KeyErrorDetector)  # ne doit jamais tourner
    r = client.post("/pipeline/run", files={"image": ("x.png", png(), "image/png")},
                    data={"category": "bottle", "graph": json.dumps(chain("buggy", 0.0, "absent"))})
    assert r.status_code == 404 and "absent" in r.json()["detail"]


@pytest.mark.parametrize("graph", [
    [1, 2],
    {"version": 1, "nodes": [{"type": "input"}], "edges": []},
    {"version": 1, "nodes": [{"id": "in", "type": "input"}], "edges": [{"source": "in"}]},
    {"version": 1, "nodes": [{"id": ["in"], "type": "input"}], "edges": []},
    {"version": 1, "nodes": [{"id": "in", "type": "input"}], "edges": [{"source": ["in"], "target": "in"}]},
    {"version": 1, "nodes": [{"id": "in", "type": "input", "params": [1]}], "edges": []},
    {"version": 1, "nodes": [{"id": "d", "type": "detector", "params": {"model": ["fake"]}}], "edges": []},
    {"version": 1, "nodes": [{"id": "d", "type": "detector",
                              "params": {"model": "fake-statistique", "threshold": "0.5"}}], "edges": []},
    {"version": 1, "nodes": [{"id": "d", "type": "detector",
                              "params": {"model": "fake-statistique", "threshold": True}}], "edges": []},
])
def test_pipeline_malformed_graph_is_422(client, graph):
    """Graphe mal formé (types inattendus, champs manquants) : 422, jamais 500."""
    r = client.post("/pipeline/run", files={"image": ("x.png", png(), "image/png")},
                    data={"category": "bottle", "graph": json.dumps(graph)})
    assert r.status_code == 422


def test_infer_keeps_model_loaded_until_shutdown(monkeypatch):
    """Le détecteur reste chargé entre deux /infer sur un même modèle ; l'arrêt de l'API le décharge."""
    from inspector.pipeline import resident

    cache = resident.DetectorCache(max_loaded=4)
    monkeypatch.setattr(resident, "CACHE", cache)
    with TestClient(app) as c:
        for _ in range(2):
            r = c.post("/infer", files={"image": ("x.png", png(), "image/png")},
                       data={"model": "fake-statistique", "category": "bottle"})
            assert r.status_code == 200
        assert cache.names() == ["fake-statistique"]
        det = cache._loaded["fake-statistique"][1]
        assert det.loaded
    assert cache.names() == [] and not det.loaded
