"""Onglet Comparaison : les modèles tournent l'un après l'autre sur la même image."""
from __future__ import annotations

import gradio as gr

from app.common import MVTEC_CATEGORIES, ensure_rgb, overlay, user_error
from inspector.core.registry import available, get
from inspector.pipeline.graph import infer

N_CARDS = 4


def _banner(text: str) -> str:
    return f"### {text}"


def _card_md(name: str, family: str, body: str = "") -> str:
    return f"**{name}**  \n*{family}*" + (f"  \n{body}" if body else "")


def build() -> None:
    names = available()[:N_CARDS]
    if len(available()) > N_CARDS:
        gr.Markdown(f"Seuls les {N_CARDS} premiers modèles du registre sont comparés.")
    with gr.Row():
        image = gr.Image(label="Image d'entrée", type="numpy", sources=["upload", "clipboard"])
        with gr.Column():
            category = gr.Dropdown(MVTEC_CATEGORIES, value=MVTEC_CATEGORIES[0], label="Catégorie MVTec")
            go = gr.Button("Comparer les modèles", variant="primary")
    banner = gr.Markdown(_banner("Aucune comparaison lancée."))

    heads, imgs, verdicts = [], [], []
    for i in range(0, N_CARDS, 2):
        with gr.Row():
            for j in range(i, i + 2):
                with gr.Column(visible=j < len(names)):
                    heads.append(gr.Markdown(""))
                    imgs.append(gr.Image(show_label=False, interactive=False))
                    verdicts.append(gr.Markdown(""))

    def compare(img, cat):
        img = ensure_rgb(img)
        if not names:
            raise gr.Error("Aucun modèle disponible dans le registre.", print_exception=False)
        total = len(names)
        h = [""] * N_CARDS
        im = [None] * N_CARDS
        v = [""] * N_CARDS
        families = {}
        for k, n in enumerate(names):
            try:
                families[n] = get(n).family
            except Exception:
                families[n] = "inconnue"
            h[k] = _card_md(n, families[n])
            v[k] = "En attente..."

        def out(text):
            return [text, *[x for k in range(N_CARDS) for x in (h[k], im[k], v[k])]]

        yield out(_banner(f"Analyse en cours : 0/{total}"))
        done = defects = 0
        for k, n in enumerate(names):
            v[k] = "Analyse en cours..."
            yield out(_banner(f"Analyse en cours : {done}/{total} ({n})"))
            try:
                res = infer(n, img, cat)  # charge, prédit, décharge
                im[k] = overlay(img, res)
                ko = res.is_defect
                defects += ko
                v[k] = f"**{'KO (défaut)' if ko else 'OK'}**  \nScore : {res.score:.3f}  \nLatence : {res.latency_ms:.0f} ms"
            except Exception as exc:
                err = user_error(f"Analyse avec {n}", exc)
                gr.Warning(str(err.message))
                v[k] = "Échec de l'analyse (voir les logs)."
            done += 1
            yield out(_banner(f"Analyse en cours : {done}/{total}"))
        yield out(_banner(f"{defects} modèles sur {total} détectent un défaut"))

    go.click(compare, [image, category], [banner] + [c for t in zip(heads, imgs, verdicts) for c in t])
