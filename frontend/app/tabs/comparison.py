"""Onglet Comparaison : les modèles tournent l'un après l'autre sur la même image."""
from __future__ import annotations

import gradio as gr

from app.common import category_dropdown, ensure_rgb, overlay, user_error
from app.client import ApiError, api, category_names, model_names

## Nombre de cartes (une par modèle comparé), sur deux colonnes.
N_CARDS = 4


def _banner(text: str) -> str:
    """!@return `text` en titre Markdown, pour la bannière d'avancement."""
    return f"### {text}"


def _card_md(name: str, family: str, body: str = "") -> str:
    """!@return l'en-tête Markdown d'une carte : nom du modèle en gras, famille en italique, puis `body`."""
    return f"**{name}**  \n*{family}*" + (f"  \n{body}" if body else "")


def build(inspection_image: gr.Image | None = None) -> None:
    """!Construit l'onglet : une image, puis une carte par modèle (les `N_CARDS` premiers du registre).

    @param inspection_image composant image de l'onglet Inspection ; accepté pour la reprise de l'image, pas encore utilisé.
    """
    all_names = model_names()
    names = all_names[:N_CARDS]
    if len(all_names) > N_CARDS:
        gr.Markdown(f"Seuls les {N_CARDS} premiers modèles du registre sont comparés.")
    with gr.Row():
        image = gr.Image(label="Image d'entrée", type="numpy", sources=["upload", "clipboard"])
        with gr.Column():
            category = category_dropdown(category_names())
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
        """Analyse l'image avec chaque modèle tour à tour ; chaque `yield` rafraîchit bannière et cartes."""
        img = ensure_rgb(img)
        if not names:
            raise gr.Error("Aucun modèle disponible (API injoignable ou registre vide).", print_exception=False)
        total = len(names)
        h = [""] * N_CARDS
        im = [None] * N_CARDS
        v = [""] * N_CARDS
        try:
            families = {m.name: m.family for m in api().models()}
        except ApiError:
            families = {}
        for k, n in enumerate(names):
            h[k] = _card_md(n, families.get(n, "inconnue"))
            v[k] = "En attente..."

        def out(text):
            """Valeurs de sortie : bannière, puis (en-tête, image, verdict) de chaque carte."""
            return [text, *[x for k in range(N_CARDS) for x in (h[k], im[k], v[k])]]

        yield out(_banner(f"Analyse en cours : 0/{total}"))
        done = defects = 0
        for k, n in enumerate(names):
            v[k] = "Analyse en cours..."
            yield out(_banner(f"Analyse en cours : {done}/{total} ({n})"))
            try:
                res = api().infer(img, n, cat)  # modèle gardé chargé par l'API après le premier appel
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

    go.click(
        compare,
        [image, category],
        [banner] + [c for t in zip(heads, imgs, verdicts) for c in t],
        api_visibility="private",
    )
