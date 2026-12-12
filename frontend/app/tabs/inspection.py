"""Onglet Inspection : une image, un modèle, un verdict."""
from __future__ import annotations

from pathlib import Path

import gradio as gr

from app.common import (EXAMPLES_DIR, MVTEC_CATEGORIES, category_dropdown, clamp01, draw_boxes,
                        ensure_rgb, mask_image, overlay, user_error)
from app.client import Result, api, category_names, model_names

## Vues proposées pour le résultat : image (avec boîtes), heatmap superposée, masque au seuil.
VIEWS = ["Image", "Heatmap", "Masque"]


def _view(state: dict | None, view: str, threshold: float):
    """Image à afficher pour la vue choisie, sans relancer le modèle."""
    if not state:
        return None
    image, res = state["image"], state["result"]
    if view == "Heatmap":
        if res.heatmap is None and not res.boxes:
            gr.Warning("Ce modèle ne fournit ni heatmap ni boîtes.")
            return image
        return overlay(image, res)
    if view == "Masque":
        m = mask_image(image, res, threshold)
        if m is None:
            gr.Warning("Ce modèle ne fournit pas de localisation : pas de masque.")
            return image
        return m
    return draw_boxes(image, res.boxes) if res.boxes else image


def _verdict(res: Result | None, threshold: float):
    """!Valeurs des champs Verdict, Score, Latence et Modèle utilisé.
    @param res dernier résultat, ou None.
    @param threshold seuil courant (non utilisé : le verdict affiche les deux classes avec le score).
    @return (étiquettes {"Défaut", "OK"}, score, latence, modèle), ou des valeurs vides sans résultat.
    """
    if res is None:
        return None, "", "", ""
    s = clamp01(res.score)
    label = {"Défaut": s, "OK": 1 - s}
    return label, f"{res.score:.3f}", f"{res.latency_ms:.0f} ms", res.model_name


def _details(res: Result | None, threshold: float, image) -> dict:
    """!Contenu du panneau « Détails techniques ».
    @param res dernier résultat, ou None.
    @param threshold seuil choisi par l'utilisateur.
    @param image image analysée, ou None.
    @return dictionnaire affiché en JSON (vide sans résultat).
    """
    if res is None:
        return {}
    return {
        "score_anomalie": res.score,
        "seuil": threshold,
        "defaut_au_seuil_courant": res.score >= threshold,
        "defaut_au_seuil_du_modele": res.is_defect,
        "latence_ms": res.latency_ms,
        "modele": res.model_name,
        "taille_image": list(image.shape[:2]) if image is not None else None,
        "heatmap": None if res.heatmap is None else list(res.heatmap.shape),
        "nb_boites": len(res.boxes),
        "note": "Le score est un score d'anomalie normalisé, pas une probabilité calibrée.",
    }


def example_rows(categories: list[str] | None = None) -> list[list[str]]:
    """!Exemples Gradio : [chemin, catégorie] pour chaque image de `app/examples/<cat>/`.

    Le nom du sous-dossier donne la catégorie ; une image hors d'un dossier de catégorie est ignorée.
    @param categories catégories proposées par la liste déroulante ; toutes celles de MVTec AD si None.
    """
    allowed = MVTEC_CATEGORIES if categories is None else categories
    files = sorted(p for p in EXAMPLES_DIR.glob("*/*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    return [[str(p), p.parent.name] for p in files if p.parent.name in allowed]


def build() -> None:
    """!Construit l'onglet : image, catégorie, modèle et seuil à gauche, résultat et verdict à droite."""
    models = model_names()
    categories = category_names()
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Image à inspecter", type="numpy", sources=["upload", "clipboard"])
            category = category_dropdown(categories)
            model = gr.Dropdown(models, value=models[0] if models else None, label="Modèle")
            threshold = gr.Slider(0, 1, value=0.5, step=0.01, label="Seuil de décision")
            with gr.Row():
                clear = gr.Button("Effacer")
                run = gr.Button("Analyser", variant="primary")
            examples = example_rows(categories)
            if examples:
                gr.Examples(examples, inputs=[image, category], label="Exemples (MVTec AD, holdout)",
                            example_labels=[f"{cat} · {Path(p).stem}" for p, cat in examples],
                            api_visibility="private")
        with gr.Column():
            out_img = gr.Image(label="Résultat", interactive=False)
            view = gr.Radio(VIEWS, value="Image", label="Affichage")
            verdict = gr.Label(label="Verdict", num_top_classes=2)
            with gr.Row():
                score = gr.Textbox(label="Score d'anomalie", interactive=False)
                latency = gr.Textbox(label="Latence", interactive=False)
                used = gr.Textbox(label="Modèle utilisé", interactive=False)
            with gr.Accordion("Détails techniques", open=False):
                details = gr.JSON(label="Détails")
    state = gr.State(None)

    def analyze(img, cat, name, thr, v):
        """Envoie l'image à l'API puis remplit les sorties ; le résultat est gardé dans `state`."""
        img = ensure_rgb(img)
        if not name:
            raise gr.Error("Aucun modèle disponible (API injoignable ou registre vide).", print_exception=False)
        try:
            res = api().infer(img, name, cat)
        except gr.Error:
            raise
        except Exception as exc:
            raise user_error(f"Analyse avec {name}", exc) from exc
        st = {"image": img, "result": res}
        return (_view(st, v, thr), *_verdict(res, thr), _details(res, thr, img), st)

    def refresh(st, thr, v):
        """Seuil ou affichage modifié : recalcul à partir du dernier Result, sans modèle."""
        if not st:
            return tuple(gr.skip() for _ in range(6))
        return (_view(st, v, thr), *_verdict(st["result"], thr),
                _details(st["result"], thr, st["image"]))

    def reset():
        """Vide l'image, les sorties et l'état, et revient à la vue Image."""
        return None, None, None, "", "", "", {}, None, "Image"

    outs = [out_img, verdict, score, latency, used, details]
    run.click(analyze, [image, category, model, threshold, view], outs + [state], api_visibility="private")
    threshold.change(refresh, [state, threshold, view], [*outs], api_visibility="private")
    view.change(refresh, [state, threshold, view], [*outs], api_visibility="private")
    clear.click(
        reset,
        None,
        [image, out_img, verdict, score, latency, used, details, state, view],
        api_visibility="private",
    )
