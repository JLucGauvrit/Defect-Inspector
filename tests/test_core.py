import os

import numpy as np
import pytest

os.environ["INSPECTOR_FAKE"] = "1"

from inspector.core.fake import register_fakes  # noqa: E402
from inspector.core.registry import available  # noqa: E402
from inspector.pipeline import graph as g  # noqa: E402

register_fakes()
IMG = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)


def test_fake_is_reproducible():
    a = g.infer(available()[0], IMG, "bottle")
    b = g.infer(available()[0], IMG, "bottle")
    assert a.score == b.score


def test_classifier_skipped_when_ok():
    graph = g.linear_graph(available()[0], 1.1, available()[1])  # seuil > 1 : jamais KO
    r = g.run(graph, IMG, "bottle")
    assert not r["is_defect"] and r["steps"][1]["skipped"]


def test_cycle_rejected():
    graph = g.linear_graph(available()[0], 0.5)
    graph["edges"].append({"source": "out", "target": "in"})
    with pytest.raises(g.GraphError):
        g.run(graph, IMG, "bottle")


def test_benchmark_missing_file(monkeypatch, tmp_path):
    from app.tabs import benchmark

    monkeypatch.setenv("INSPECTOR_BENCHMARK_PATH", str(tmp_path / "absent.json"))
    rows, msg = benchmark.load_rows()
    assert rows == [] and "introuvable" in msg
