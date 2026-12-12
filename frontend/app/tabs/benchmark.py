"""Onglet Benchmark : lecture seule de results/benchmark.json via l'API, rien n'est recalculé.

Le schéma du fichier est décrit dans `inspector.benchmark` (côté API). Une métrique
absente s'affiche comme vide.
"""
from __future__ import annotations

import gradio as gr
import pandas as pd

from app.client import ApiError, api

## Colonnes du tableau de résultats, dans l'ordre d'affichage.
COLUMNS = ["Modèle", "Famille", "AUROC image", "AUROC pixel", "F1", "Latence (ms)",
           "Images de défauts requises"]
## Valeur des filtres qui désactive le filtrage.
ALL = "Tous"


def load_rows() -> tuple[list[dict], str]:
    """Retourne (lignes, message). Message vide si tout va bien."""
    try:
        return api().benchmark()
    except ApiError as exc:
        return [], f"Résultats indisponibles : {exc}"


def _num(x):
    """!@return `x` en float si c'est un nombre (booléens exclus), sinon None (cellule vide)."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _filter(rows: list[dict], dataset: str, hardware: str) -> list[dict]:
    """!Garde les lignes du dataset et du matériel choisis.
    @param rows lignes du benchmark.
    @param dataset nom du dataset, ou `ALL`.
    @param hardware "CPU", "GPU" (casse ignorée) ou `ALL`.
    @return les lignes retenues.
    """
    out = rows
    if dataset != ALL:
        out = [r for r in out if r.get("dataset") == dataset]
    if hardware != ALL:
        out = [r for r in out if str(r.get("hardware", "")).lower() == hardware.lower()]
    return out


def _frames(rows: list[dict]):
    """!Prépare les données des trois affichages.
    @param rows lignes déjà filtrées.
    @return (tableau, AUROC par catégorie, AUROC selon la latence), en DataFrames pandas.
    """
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
    """!Construit l'onglet : filtres, tableau et graphiques, rechargés au démarrage de la page.
    @param demo application, pour l'événement de chargement de page.
    """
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
        """Relit le benchmark via l'API, met à jour la liste des datasets et les trois affichages."""
        rows, err = load_rows()
        datasets = [ALL] + sorted({r["dataset"] for r in rows if r.get("dataset")})
        ds = ds if ds in datasets else ALL
        t, b, s = _frames(_filter(rows, ds, hw))
        return (gr.update(value=err, visible=bool(err)), gr.update(choices=datasets, value=ds),
                t, b, s)

    outs = [msg, dataset, table, bar, scatter]
    reload_btn.click(update, [dataset, hardware], outs, api_visibility="private")
    dataset.input(update, [dataset, hardware], outs, api_visibility="private")
    hardware.input(update, [dataset, hardware], outs, api_visibility="private")
    demo.load(update, [dataset, hardware], outs, api_visibility="private")
