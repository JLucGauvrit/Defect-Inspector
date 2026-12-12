"""Tests du contrat commun : détecteurs factices, exécution et validation du graphe, lecture du benchmark."""
import os

import numpy as np
import pytest

os.environ["INSPECTOR_FAKE"] = "1"

from inspector import benchmark  # noqa: E402
from inspector.core.fake import register_fakes  # noqa: E402
from inspector.core.registry import available  # noqa: E402
from inspector.pipeline import graph as g  # noqa: E402

register_fakes()
IMG = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)


def chain(detector: str, threshold: float, classifier: str | None = None) -> dict:
    """Graphe linéaire entrée -> détecteur [-> classifieur] -> sortie."""
    nodes = [{"id": "in", "type": "input"},
             {"id": "det", "type": "detector", "params": {"model": detector, "threshold": threshold}}]
    if classifier:
        nodes.append({"id": "clf", "type": "classifier", "params": {"model": classifier, "threshold": threshold}})
    nodes.append({"id": "out", "type": "output", "params": {"mode": "verdict"}})
    ids = [n["id"] for n in nodes]
    return {"version": g.SCHEMA_VERSION, "nodes": nodes,
            "edges": [{"source": a, "target": b} for a, b in zip(ids, ids[1:])]}


def test_fake_is_reproducible():
    """Un détecteur factice donne le même score deux fois sur la même image."""
    a = g.infer(available()[0], IMG, "bottle")
    b = g.infer(available()[0], IMG, "bottle")
    assert a.score == b.score


def test_classifier_skipped_when_ok():
    """Le classifieur ne tourne pas quand le détecteur conclut OK : son étape est marquée sautée."""
    r = g.run(chain(available()[0], 1.1, available()[1]), IMG, "bottle")  # seuil > 1 : jamais KO
    assert not r["is_defect"] and r["steps"][1]["skipped"]


def test_cycle_rejected():
    """Un graphe avec un cycle est refusé (GraphError)."""
    graph = chain(available()[0], 0.5)
    graph["edges"].append({"source": "out", "target": "in"})
    with pytest.raises(g.GraphError):
        g.run(graph, IMG, "bottle")


def test_detector_without_model_rejected():
    """Un nœud détecteur sans paramètre `model` est refusé (GraphError)."""
    graph = chain(available()[0], 0.5)
    graph["nodes"][1]["params"].pop("model")
    with pytest.raises(g.GraphError):
        g.run(graph, IMG, "bottle")


def test_benchmark_missing_file(monkeypatch, tmp_path):
    """Fichier de benchmark absent : aucune ligne et un message « introuvable »."""
    monkeypatch.setenv("INSPECTOR_BENCHMARK_PATH", str(tmp_path / "absent.json"))
    rows, msg = benchmark.load_rows()
    assert rows == [] and "introuvable" in msg
