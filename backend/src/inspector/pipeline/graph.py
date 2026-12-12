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

import math
from typing import Any

import numpy as np

from inspector.core.registry import available
from inspector.core.result import Result
from inspector.pipeline import resident

## Version du schéma JSON acceptée (champ `version` du graphe).
SCHEMA_VERSION = 1
## Types de nœud reconnus.
NODE_TYPES = {"input", "detector", "classifier", "output"}
## Modes de sortie du nœud `output` : verdict seul, ou verdict et heatmap.
OUTPUT_MODES = ("verdict", "verdict+heatmap")


class GraphError(ValueError):
    """Graphe invalide (message destiné à l'utilisateur)."""


class UnknownModelError(LookupError):
    """Modèle absent du registre (message destiné à l'utilisateur)."""


def _check_model(name: str) -> None:
    """!@throws UnknownModelError si `name` n'est pas dans le registre."""
    if name not in available():
        raise UnknownModelError(f"Modèle inconnu : {name!r}. Disponibles : {available()}")


def infer(name: str, image: np.ndarray, category: str) -> Result:
    """!Prédit avec un détecteur chargé au premier usage puis gardé entre les appels.

    Le chargement et l'éviction (LRU borné, nouvel essai sur mémoire épuisée) sont ceux de
    `inspector.pipeline.resident.CACHE`.
    @param name nom du modèle dans le registre.
    @param image image HxWx3 uint8 (RGB).
    @param category catégorie MVTec.
    @return le `Result` du détecteur.
    @throws UnknownModelError si le modèle n'est pas enregistré.
    """
    _check_model(name)
    return resident.CACHE.predict(name, image, category)


def _check_node(n: dict[str, Any]) -> None:
    """!Valide le type et les paramètres d'un nœud, et l'existence de son modèle, avant toute inférence.
    @throws GraphError nœud mal formé.
    @throws UnknownModelError modèle non enregistré.
    """
    if n.get("type") not in NODE_TYPES:
        raise GraphError(f"Type de nœud inconnu : {n.get('type')!r}")
    p = n.get("params", {})
    if not isinstance(p, dict):
        raise GraphError(f"Nœud {n['id']!r} : `params` doit être un objet.")
    if n["type"] not in ("detector", "classifier"):
        return
    if not p.get("model") or not isinstance(p["model"], str):
        raise GraphError(f"Nœud {n['id']!r} : paramètre `model` manquant.")
    t = p.get("threshold", 0.5)
    # au-delà de [0, 1] le verdict est constant (seuil 1.1 : jamais KO), ce qui reste un usage valide
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        raise GraphError(f"Nœud {n['id']!r} : `threshold` doit être un nombre.")
    _check_model(p["model"])


def _order(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """!Valide le graphe et trie ses nœuds dans l'ordre d'exécution (tri topologique de Kahn).
    @param graph graphe JSON (version, nodes, edges).
    @return les nœuds, chaque nœud après ceux dont il dépend.
    @throws GraphError si le format est invalide, si une arête vise un nœud inconnu, s'il y a un cycle,
            ou s'il n'y a pas exactement une entrée, une sortie et au moins un détecteur.
    @throws UnknownModelError si un nœud cite un modèle absent du registre.
    """
    if not isinstance(graph, dict):
        raise GraphError("Le graphe doit être un objet JSON.")
    if graph.get("version") != SCHEMA_VERSION:
        raise GraphError(f"Version de graphe non supportée : {graph.get('version')!r}")
    raw_nodes, edges = graph.get("nodes", []), graph.get("edges", [])
    if not isinstance(raw_nodes, list) or not all(isinstance(n, dict) and isinstance(n.get("id"), str)
                                                  for n in raw_nodes):
        raise GraphError("Chaque nœud doit être un objet avec un `id` texte.")
    if not isinstance(edges, list) or not all(
            isinstance(e, dict) and isinstance(e.get("source"), str) and isinstance(e.get("target"), str)
            for e in edges):
        raise GraphError("Chaque arête doit être un objet avec `source` et `target` texte.")
    nodes = {n["id"]: n for n in raw_nodes}
    for n in nodes.values():
        _check_node(n)
    indeg = {i: 0 for i in nodes}
    out: dict[str, list[str]] = {i: [] for i in nodes}
    for e in edges:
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
            verdict = bool(res.score >= threshold)
            current = res
            steps.append({"node": node["id"], "model": res.model_name, "score": float(res.score),
                          "threshold": threshold, "is_defect": verdict,
                          "latency_ms": float(res.latency_ms)})
        elif node["type"] == "output":
            mode = p.get("mode", "verdict")
    return {"steps": steps, "is_defect": bool(verdict),
            "score": float(current.score) if current else 0.0, "result": current, "output_mode": mode}
