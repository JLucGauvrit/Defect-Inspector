"""Assemblage de l'UI : en-tête, onglets et pied de page. Lancement : python -m app.app

Aucun modèle ici : les onglets passent par l'API d'inférence (`app.client`).
"""
from __future__ import annotations

import logging
import os

import gradio as gr

from app.client import model_names
from app.common import GITHUB_URL
from app.tabs import benchmark, comparison, inspection, pipeline

logging.basicConfig(level=logging.INFO)

## Dépôt de poids par défaut sur le Hugging Face Hub, si `INSPECTOR_WEIGHTS_REPO` n'est pas défini.
DEFAULT_WEIGHTS_REPO = "Jihlrook/defect-inspector-weights"

## Lien de l'attribution des images, affiché en pied de page.
MVTEC_URL = "https://www.mvtec.com/company/research/datasets/mvtec-ad"


def weights_repo() -> str:
    """!Dépôt Hugging Face des poids, lu à chaque appel dans `INSPECTOR_WEIGHTS_REPO`.
    @return l'identifiant `auteur/nom` du dépôt ; `DEFAULT_WEIGHTS_REPO` si la variable est absente ou vide.
    """
    return os.environ.get("INSPECTOR_WEIGHTS_REPO", "").strip() or DEFAULT_WEIGHTS_REPO


def models_phrase(n_models: int) -> str:
    """!Phrase sur le nombre de modèles disponibles, selon l'effectif réel.
    @param n_models nombre de modèles renvoyés par l'API ; 0 si elle ne répond pas.
    @return « 1 modèle disponible », « N modèles disponibles », ou une chaîne vide si aucun modèle.
    """
    if n_models <= 0:
        return ""
    if n_models == 1:
        return "1 modèle disponible"
    return f"{n_models} modèles disponibles"


def header_markdown(n_models: int, weights_repo: str) -> str:
    """!En-tête de la page : présentation du projet, nombre de modèles et liens.
    @param n_models nombre de modèles disponibles (0 : aucun nombre affiché).
    @param weights_repo dépôt Hugging Face des poids, lié depuis l'en-tête.
    @return le texte Markdown de l'en-tête.
    """
    lines = [
        "# Defect Inspector",
        "Détection de défauts industriels sur le jeu de données MVTec AD.",
    ]
    phrase = models_phrase(n_models)
    if phrase:
        lines[-1] += f" {phrase}."
    lines.append("Choisis un exemple, clique Analyser.  ")
    lines.append(
        f"[GitHub]({GITHUB_URL}) · [Hugging Face, poids]"
        f"(https://huggingface.co/{weights_repo})"
    )
    return "\n".join(lines)


def footer_markdown() -> str:
    """!Attribution des images MVTec AD, en pied de page.
    @return le texte Markdown du pied de page, avec le lien vers la page du jeu de données.
    """
    return f"Images : [MVTec AD]({MVTEC_URL}), MVTec Software GmbH, CC BY-NC-SA 4.0"


## Pied de page sans le lien « Utiliser via API » : aucun endpoint n'est public.
FOOTER_LINKS = ["gradio", "settings"]


def build_demo() -> gr.Blocks:
    """!Construit l'interface : en-tête, puis les onglets Inspection, Comparaison, Benchmark et Pipeline, puis le pied de page.

    La file d'attente traite une requête à la fois : l'API n'a qu'un GPU.
    @return l'application Gradio, prête à être lancée.
    """
    n_models = len(model_names())
    with gr.Blocks(title="Defect Inspector") as demo:
        gr.Markdown(header_markdown(n_models, weights_repo()))
        with gr.Tab("Inspection"):
            image = inspection.build()
        with gr.Tab("Comparaison"):
            comparison.build(image)
        with gr.Tab("Benchmark"):
            benchmark.build(demo)
        with gr.Tab("Pipeline"):
            pipeline.build(demo)
        gr.Markdown(footer_markdown())
    demo.queue(default_concurrency_limit=1)
    return demo


## Application construite à l'import, servie par `demo.launch` ou rechargée par `dev.py`.
demo = build_demo()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, footer_links=FOOTER_LINKS)
