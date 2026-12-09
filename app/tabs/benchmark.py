"""Onglet Benchmark : lecture seule de results/benchmark.json, rien n'est recalculé.

Schéma attendu (toutes les métriques sont optionnelles, une valeur absente
s'affiche comme vide) :
  {"rows": [{"model": str, "family": str, "dataset": str, "hardware": "cpu"|"gpu",
             "auroc_image": float|null, "auroc_pixel": float|null, "f1": float|null,
             "latency_ms": float|null, "needs_defect_images": bool|null,
             "per_category": {"bottle": float, ...}}]}
Une liste JSON de lignes est aussi acceptée.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import gradio as gr
import pandas as pd

from app.common import ROOT

log = logging.getLogger("inspector.app")

COLUMNS = ["Modèle", "Famille", "AUROC image", "AUROC pixel", "F1", "Latence (ms)",
           "Images de défauts requises"]
ALL = "Tous"


def _path() -> Path:
    return Path(os.environ.get("INSPECTOR_BENCHMARK_PATH", ROOT / "results" / "benchmark.json"))


def load_rows() -> tuple[list[dict], str]:
    """Retourne (lignes, message). Message vide si tout va bien."""
    p = _path()
    if not p.exists():
        return [], f"Fichier `{p.name}` introuvable : aucun résultat à afficher. Lance le benchmark pour le générer."
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("benchmark illisible : %s", exc)
        return [], f"Fichier `{p.name}` illisible ou invalide (JSON). Aucun résultat affiché."
    rows = data.get("rows", []) if isinstance(data, dict) else data
    rows = [r for r in rows if isinstance(r, dict) and r.get("model")] if isinstance(rows, list) else []
    if not rows:
        return [], f"Fichier `{p.name}` vide : aucun résultat à afficher."
    return rows, ""


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _filter(rows: list[dict], dataset: str, hardware: str) -> list[dict]:
    out = rows
    if dataset != ALL:
        out = [r for r in out if r.get("dataset") == dataset]
    if hardware != ALL:
        out = [r for r in out if str(r.get("hardware", "")).lower() == hardware.lower()]
    return out


def _frames(rows: list[dict]):
    table = pd.DataFrame(
        [{"Modèle": r["model"], "Famille": r.get("family") or None,
          "AUROC image": _num(r.get("auroc_image")), "AUROC pixel": _num(r.get("auroc_pixel")),
          "F1": _num(r.get("f1")), "Latence (ms)": _num(r.get("latency_ms")),
          "Images de défauts requises": {True: "Oui", False: "Non"}.get(r.get("needs_defect_images"))}
         for r in rows], columns=COLUMNS)
    per_cat = pd.DataFrame(
        [{"Catégorie": c, "AUROC image": _num(v), "Modèle": r["model"]}
         for r in rows for c, v in (r.get("per_category") or {}).items() if _num(v) is not None],
        columns=["Catégorie", "AUROC image", "Modèle"])
    scatter = pd.DataFrame(
        [{"Latence (ms)": _num(r.get("latency_ms")), "AUROC image": _num(r.get("auroc_image")),
          "Modèle": r["model"]}
         for r in rows if _num(r.get("latency_ms")) is not None and _num(r.get("auroc_image")) is not None],
        columns=["Latence (ms)", "AUROC image", "Modèle"])
    return table, per_cat, scatter


def build(demo: gr.Blocks) -> None:
    msg = gr.Markdown(visible=False)
    with gr.Row():
        dataset = gr.Dropdown([ALL], value=ALL, label="Dataset")
        hardware = gr.Dropdown([ALL, "CPU", "GPU"], value=ALL, label="Matériel")
        reload_btn = gr.Button("Recharger le fichier")
    table = gr.Dataframe(headers=COLUMNS, interactive=False, label="Résultats", wrap=True)
    with gr.Row():
        bar = gr.BarPlot(x="Catégorie", y="AUROC image", color="Modèle", title="AUROC image par catégorie",
                         y_lim=[0, 1], x_title="Catégorie", y_title="AUROC image")
        scatter = gr.ScatterPlot(x="Latence (ms)", y="AUROC image", color="Modèle",
                                 title="Précision (AUROC image) vs latence", y_lim=[0, 1])

    def update(ds, hw):
        rows, err = load_rows()
        datasets = [ALL] + sorted({r["dataset"] for r in rows if r.get("dataset")})
        ds = ds if ds in datasets else ALL
        t, b, s = _frames(_filter(rows, ds, hw))
        return (gr.update(value=err, visible=bool(err)), gr.update(choices=datasets, value=ds),
                t, b, s)

    outs = [msg, dataset, table, bar, scatter]
    reload_btn.click(update, [dataset, hardware], outs)
    dataset.input(update, [dataset, hardware], outs)
    hardware.input(update, [dataset, hardware], outs)
    demo.load(update, [dataset, hardware], outs)
