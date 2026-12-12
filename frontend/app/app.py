"""Assemblage de l'UI : en-tête et onglets. Lancement : python -m app.app

Aucun modèle ici : les onglets passent par l'API d'inférence (`app.client`).
"""
from __future__ import annotations

import logging

import gradio as gr

from app.common import GITHUB_URL, HF_URL
from app.tabs import benchmark, comparison, inspection, pipeline

logging.basicConfig(level=logging.INFO)


def build_demo() -> gr.Blocks:
    """!Construit l'interface : en-tête, puis les onglets Inspection, Comparaison, Benchmark et Pipeline.

    La file d'attente traite une requête à la fois : l'API n'a qu'un GPU.
    @return l'application Gradio, prête à être lancée.
    """
    with gr.Blocks(title="Defect Inspector") as demo:
        gr.Markdown(
            "# Defect Inspector\n"
            "Détection de défauts industriels : 4 approches comparées sur MVTec AD  \n"
            f"[GitHub]({GITHUB_URL}) · [Hugging Face Hub]({HF_URL})"
        )
        with gr.Tab("Inspection"):
            image = inspection.build()
        with gr.Tab("Comparaison"):
            comparison.build(image)
        with gr.Tab("Benchmark"):
            benchmark.build(demo)
        with gr.Tab("Pipeline"):
            pipeline.build(demo)
    demo.queue(default_concurrency_limit=1)
    return demo


## Pied de page sans le lien « Utiliser via API » : aucun endpoint n'est public.
FOOTER_LINKS = ["gradio", "settings"]

## Application construite à l'import, servie par `demo.launch` ou rechargée par `dev.py`.
demo = build_demo()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, footer_links=FOOTER_LINKS)
