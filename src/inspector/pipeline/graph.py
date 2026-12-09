"""Graphe de pipeline (JSON) et son exécuteur.

Schéma v1 :
  {"version": 1,
   "nodes": [{"id": str, "type": "input"|"detector"|"classifier"|"output", "params": {...}}],
   "edges": [{"source": id, "target": id}]}

Sémantique : les nœuds s'exécutent dans l'ordre topologique. Un `classifier`
ne tourne que si l'étape précédente a conclu à un défaut (KO) ; son verdict
remplace alors le verdict final. Le registre n'expose que des détecteurs :
tout modèle enregistré peut donc servir de seconde étape de confirmation.
"""
from __future__ import annotations

import gc
from typing import Any

import numpy as np

from inspector.core.registry import get
from inspector.core.result import Result

SCHEMA_VERSION = 1
NODE_TYPES = {"input", "detector", "classifier", "output"}
OUTPUT_MODES = ("verdict", "verdict+heatmap")


class GraphError(ValueError):
    """Graphe invalide (message destiné à l'utilisateur)."""


def infer(name: str, image: np.ndarray, category: str) -> Result:
    """Charge un modèle, prédit, puis le décharge (économie de VRAM)."""
    det = get(name)
    det.load()
    try:
        return det.predict(image, category)
    finally:
        det.unload()
        del det
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def linear_graph(detector: str, threshold: float, classifier: str | None = None,
                 output: str = "verdict") -> dict[str, Any]:
    nodes = [{"id": "in", "type": "input", "params": {}},
             {"id": "det", "type": "detector", "params": {"model": detector, "threshold": threshold}}]
    last = "det"
    if classifier:
        nodes.append({"id": "clf", "type": "classifier",
                      "params": {"model": classifier, "threshold": threshold}})
        last = "clf"
    nodes.append({"id": "out", "type": "output", "params": {"mode": output}})
    chain = ["in", "det"] + (["clf"] if classifier else []) + ["out"]
    edges = [{"source": a, "target": b} for a, b in zip(chain, chain[1:])]
    return {"version": SCHEMA_VERSION, "nodes": nodes, "edges": edges}


def _order(graph: dict[str, Any]) -> list[dict[str, Any]]:
    if graph.get("version") != SCHEMA_VERSION:
        raise GraphError(f"Version de graphe non supportée : {graph.get('version')!r}")
    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    for n in nodes.values():
        if n.get("type") not in NODE_TYPES:
            raise GraphError(f"Type de nœud inconnu : {n.get('type')!r}")
    indeg = {i: 0 for i in nodes}
    out: dict[str, list[str]] = {i: [] for i in nodes}
    for e in graph.get("edges", []):
        if e["source"] not in nodes or e["target"] not in nodes:
            raise GraphError("Arête vers un nœud inexistant.")
        indeg[e["target"]] += 1
        out[e["source"]].append(e["target"])
    queue = [i for i, d in indeg.items() if d == 0]
    ordered: list[dict[str, Any]] = []
    while queue:
        i = queue.pop(0)
        ordered.append(nodes[i])
        for t in out[i]:
            indeg[t] -= 1
            if indeg[t] == 0:
                queue.append(t)
    if len(ordered) != len(nodes):
        raise GraphError("Le graphe contient un cycle.")
    types = [n["type"] for n in ordered]
    if types.count("input") != 1 or types.count("output") != 1 or "detector" not in types:
        raise GraphError("Il faut exactement une entrée, une sortie et au moins un détecteur.")
    return ordered


def run(graph: dict[str, Any], image: np.ndarray, category: str) -> dict[str, Any]:
    """Exécute le graphe. Retourne {"steps": [...], "is_defect": bool, "score": float,
    "result": Result | None, "output_mode": str}."""
    steps: list[dict[str, Any]] = []
    current: Result | None = None
    verdict: bool | None = None
    mode = "verdict"
    for node in _order(graph):
        p = node.get("params", {})
        if node["type"] in ("detector", "classifier"):
            if node["type"] == "classifier" and not verdict:
                steps.append({"node": node["id"], "skipped": True,
                              "reason": "étape précédente OK"})
                continue
            res = infer(p["model"], image, category)
            threshold = float(p.get("threshold", 0.5))
            verdict = res.score >= threshold
            current = res
            steps.append({"node": node["id"], "model": res.model_name, "score": res.score,
                          "threshold": threshold, "is_defect": verdict,
                          "latency_ms": res.latency_ms})
        elif node["type"] == "output":
            mode = p.get("mode", "verdict")
    return {"steps": steps, "is_defect": bool(verdict),
            "score": current.score if current else 0.0, "result": current, "output_mode": mode}
