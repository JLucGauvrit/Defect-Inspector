"""Tests de l'en-tête, du lien de poids, de l'attribution et de l'onglet Pipeline (T5)."""
import gradio as gr

from app import app as app_module
from app.app import DEFAULT_WEIGHTS_REPO, footer_markdown, header_markdown, models_phrase, weights_repo
from app.tabs import pipeline


def _markdown_texts(demo: gr.Blocks) -> list[str]:
    """!Textes de tous les composants Markdown d'une application.
    @param demo application Gradio construite.
    @return la liste des valeurs Markdown, dans l'ordre des blocs.
    """
    return [str(b.value) for b in demo.blocks.values() if isinstance(b, gr.Markdown)]


def test_header_zero_models_shows_no_count():
    """Sans modèle disponible, l'en-tête n'affiche aucun nombre."""
    text = header_markdown(0, "org/poids")
    assert "modèle" not in text
    assert "Choisis un exemple, clique Analyser." in text
    assert "MVTec AD" in text


def test_header_one_model():
    """Un seul modèle : phrase au singulier."""
    assert models_phrase(1) == "1 modèle disponible"
    assert "1 modèle disponible." in header_markdown(1, "org/poids")


def test_header_four_models():
    """Quatre modèles : le nombre suit l'effectif réel, sans l'ancienne formule figée."""
    text = header_markdown(4, "org/poids")
    assert "4 modèles disponibles." in text
    assert "4 approches" not in text


def test_weights_repo_default_and_env(monkeypatch):
    """Dépôt par défaut sans variable, et lu depuis INSPECTOR_WEIGHTS_REPO sinon."""
    monkeypatch.delenv("INSPECTOR_WEIGHTS_REPO", raising=False)
    assert weights_repo() == DEFAULT_WEIGHTS_REPO == "Jihlrook/defect-inspector-weights"
    monkeypatch.setenv("INSPECTOR_WEIGHTS_REPO", "autre/depot")
    assert weights_repo() == "autre/depot"


def test_header_links_weights_repo_from_env(monkeypatch):
    """Le lien de l'en-tête pointe vers le dépôt donné par l'environnement."""
    monkeypatch.setenv("INSPECTOR_WEIGHTS_REPO", "autre/depot")
    monkeypatch.setattr(app_module, "model_names", lambda: [])
    demo = app_module.build_demo()
    texts = _markdown_texts(demo)
    assert any("https://huggingface.co/autre/depot" in t for t in texts)
    assert not any("Jihlrook/defect-inspector-weights" in t for t in texts)


def test_footer_attribution_in_ui(monkeypatch):
    """Le pied de page cite MVTec AD avec la licence, et le lien vers le jeu de données."""
    monkeypatch.setattr(app_module, "model_names", lambda: [])
    texts = _markdown_texts(app_module.build_demo())
    footer = footer_markdown()
    assert "Images : " in footer and "CC BY-NC-SA 4.0" in footer
    assert "https://www.mvtec.com/company/research/datasets/mvtec-ad" in footer
    assert footer in texts


def test_pipeline_ui_has_no_workflowbuilder_message(monkeypatch):
    """L'onglet Pipeline n'affiche aucun message interne sur gradio_workflowbuilder."""
    monkeypatch.setattr(pipeline, "model_names", lambda: [])
    monkeypatch.setattr(pipeline, "category_names", lambda: [])
    with gr.Blocks() as demo:
        pipeline.build(demo)
    texts = _markdown_texts(demo)
    assert not any("gradio_workflowbuilder" in t for t in texts)
    labels = [str(getattr(b, "label", "")) for b in demo.blocks.values()]
    assert not any("workflowbuilder" in s for s in labels)


def test_pipeline_json_accordion_closed(monkeypatch):
    """Le JSON du graphe est dans un accordéon « Voir le JSON » fermé par défaut."""
    monkeypatch.setattr(pipeline, "model_names", lambda: [])
    monkeypatch.setattr(pipeline, "category_names", lambda: [])
    with gr.Blocks() as demo:
        pipeline.build(demo)
    accordions = [b for b in demo.blocks.values() if isinstance(b, gr.Accordion)]
    assert [a.label for a in accordions] == ["Voir le JSON"]
    assert accordions[0].open is False


def test_no_public_api_with_pipeline_gallery(monkeypatch):
    """La galerie d'exemples de Pipeline reste privée : aucun endpoint public."""
    monkeypatch.setattr(app_module, "model_names", lambda: [])
    demo = app_module.build_demo()
    exposed = [fn.name for fn in demo.fns.values() if fn.fn and fn.api_visibility != "private"]
    assert exposed == []
