"""Onglet Pipeline : graphe configurable, exporté en JSON (schéma v1) et exécuté par l'API.

L'éditeur de nœuds `gradio_workflowbuilder` n'est pas utilisé : voir `_editor_status`.
La version de secours est une liste d'étapes configurables.
"""
from __future__ import annotations

import json
import tempfile
from importlib import metadata
from pathlib import Path

import gradio as gr

from app.client import api, category_names, model_names
from app.common import category_dropdown, ensure_rgb, overlay, user_error

## Choix « pas de classifieur » dans la liste déroulante.
NONE = "Aucun"
## Version du schéma de graphe attendue par l'API (`inspector.pipeline.graph`).
SCHEMA_VERSION = 1
## Modes de sortie acceptés par l'API : verdict seul, ou verdict et heatmap.
OUTPUT_MODES = ("verdict", "verdict+heatmap")


def _editor_status() -> str:
    """Explique pourquoi l'éditeur de nœuds n'est pas utilisé, selon l'environnement réel."""
    try:
        gr_ver = metadata.version("gradio")
    except metadata.PackageNotFoundError:
        gr_ver = "?"
    try:
        wb = metadata.version("gradio_workflowbuilder")
    except metadata.PackageNotFoundError:
        wb = None
    reasons = []
    if wb is None:
        reasons.append("`gradio_workflowbuilder` n'est pas installé")
    elif int(gr_ver.split(".")[0]) >= 6:
        reasons.append(f"`gradio_workflowbuilder` {wb} exige gradio<6 (installé : {gr_ver})")
    reasons.append("sa palette de nœuds est orientée agents LLM (aucun nœud détecteur)")
    return "Éditeur de nœuds non utilisé : " + ", ".join(reasons) + ". Version de secours ci-dessous."


def linear_graph(detector: str, threshold: float, classifier: str | None = None,
                 output: str = "verdict") -> dict:
    """Graphe entrée -> détecteur [-> classifieur si KO] -> sortie, au schéma v1."""
    nodes = [{"id": "in", "type": "input", "params": {}},
             {"id": "det", "type": "detector", "params": {"model": detector, "threshold": threshold}}]
    if classifier:
        nodes.append({"id": "clf", "type": "classifier",
                      "params": {"model": classifier, "threshold": threshold}})
    nodes.append({"id": "out", "type": "output", "params": {"mode": output}})
    ids = [n["id"] for n in nodes]
    edges = [{"source": a, "target": b} for a, b in zip(ids, ids[1:])]
    return {"version": SCHEMA_VERSION, "nodes": nodes, "edges": edges}


def _export(detector, threshold, use_clf, classifier, output) -> dict:
    """!Graphe correspondant aux valeurs du formulaire (classifieur ignoré si décoché ou « Aucun »).
    @return graphe au schéma v1, voir `linear_graph`.
    """
    return linear_graph(detector, threshold, classifier if use_clf and classifier != NONE else None,
                        output)


def build(demo: gr.Blocks) -> None:
    """!Construit l'onglet : étapes du pipeline et JSON à gauche, exécution sur une image à droite.
    @param demo application, pour générer le JSON au chargement de la page.
    """
    models = model_names()
    gr.Markdown(_editor_status())
    with gr.Row():
        with gr.Column():
            detector = gr.Dropdown(models, value=models[0] if models else None, label="1. Détecteur")
            threshold = gr.Slider(0, 1, value=0.5, step=0.01, label="2. Seuil")
            use_clf = gr.Checkbox(label="3. Classifieur si KO (seconde étape de confirmation)")
            classifier = gr.Dropdown([NONE] + models, value=NONE, label="Modèle du classifieur")
            output = gr.Radio(list(OUTPUT_MODES), value="verdict", label="4. Sortie")
            graph_json = gr.JSON(label="Graphe (JSON)")
            download = gr.DownloadButton("Télécharger le JSON", value=None)
        with gr.Column():
            image = gr.Image(label="Image de test", type="numpy", sources=["upload", "clipboard"])
            category = category_dropdown(category_names())
            run = gr.Button("Exécuter le pipeline", variant="primary")
            out_img = gr.Image(label="Résultat", interactive=False)
            verdict = gr.Label(label="Verdict final", num_top_classes=2)
            trace = gr.JSON(label="Étapes exécutées")

    def refresh(det, thr, clf_on, clf, out):
        """Régénère le graphe affiché et le fichier JSON téléchargeable."""
        graph = _export(det, thr, clf_on, clf, out)
        path = Path(tempfile.mkdtemp()) / "pipeline.json"
        path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
        return graph, gr.DownloadButton(value=str(path))

    cfg = [detector, threshold, use_clf, classifier, output]
    for c in cfg:
        c.change(refresh, cfg, [graph_json, download], api_visibility="private")

    demo.load(refresh, cfg, [graph_json, download], api_visibility="private")

    def execute(img, cat, det, thr, clf_on, clf, out):
        """Fait exécuter le graphe par l'API, puis affiche l'image, le verdict final et la trace des étapes."""
        img = ensure_rgb(img)
        if not det:
            raise gr.Error("Aucun modèle disponible (API injoignable ou registre vide).", print_exception=False)
        try:
            r = api().run_pipeline(_export(det, thr, clf_on, clf, out), img, cat)
        except Exception as exc:
            raise user_error("Exécution du pipeline", exc) from exc
        res = r["result"]
        shown = overlay(img, res) if r["output_mode"] == "verdict+heatmap" and res else img
        s = min(1.0, max(0.0, r["score"]))
        label = {"Défaut": s, "OK": 1 - s} if r["is_defect"] else {"OK": 1 - s, "Défaut": s}
        steps = [{k: v for k, v in st.items()} for st in r["steps"]]
        return shown, label, {"verdict_final": "KO" if r["is_defect"] else "OK", "etapes": steps}

    run.click(execute, [image, category] + cfg, [out_img, verdict, trace], api_visibility="private")
