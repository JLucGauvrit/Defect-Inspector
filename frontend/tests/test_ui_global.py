"""Tests de l'en-tête, du lien de poids, de l'attribution et de l'onglet Pipeline (T5)."""
import gradio as gr
import pytest
from PIL import Image

from app import app as app_module
from app import common
from app.app import DEFAULT_WEIGHTS_REPO, footer_markdown, header_markdown, models_phrase, weights_repo
from app.client import ApiClient, ApiError
from app.tabs import pipeline


@pytest.fixture
def offline(monkeypatch):
    """!API absente : chaque appel échoue tout de suite, sans attendre le délai de connexion.
    @param monkeypatch outil pytest de remplacement d'attributs.
    """

    def _down(self, method, path, **kw):
        """Simule une API injoignable."""
        raise ApiError("API injoignable (test)")

    monkeypatch.setattr(ApiClient, "_call", _down)


def _markdown_texts(demo: gr.Blocks) -> list[str]:
    """!Textes de tous les composants Markdown d'une application.
    @param demo application Gradio construite.
    @return la liste des valeurs Markdown, dans l'ordre des blocs.
    """
    return [str(b.value) for b in demo.blocks.values() if isinstance(b, gr.Markdown)]


def _pipeline_demo() -> gr.Blocks:
    """!Application minimale contenant uniquement l'onglet Pipeline.
    @return l'application construite ; l'API doit être hors ligne ou patchée.
    """
    with gr.Blocks() as demo:
        pipeline.build(demo)
    return demo


def test_header_zero_models_shows_no_count():
    """Sans modèle disponible, l'en-tête n'affiche aucun nombre."""
    text = header_markdown(0, "org/poids")
    assert "modèle" not in text
    assert "Choisis un exemple, clique Analyser." in text
    assert "MVTec AD" in text


def test_header_one_model():
    """Un seul modèle : phrase au singulier, sur la ligne du projet."""
    assert models_phrase(1) == "1 modèle disponible"
    assert "1 modèle disponible." in header_markdown(1, "org/poids")


def test_header_four_models_and_line_break():
    """Quatre modèles : le nombre suit l'effectif réel ; la phrase d'action est sur sa propre ligne."""
    text = header_markdown(4, "org/poids")
    assert "4 modèles disponibles." in text
    assert "4 approches" not in text
    lines = text.split("\n")
    assert lines[1].endswith("  ")
    assert lines[2] == "Choisis un exemple, clique Analyser.  "


def test_weights_repo_default_and_env(monkeypatch):
    """Dépôt par défaut sans variable, et lu depuis INSPECTOR_WEIGHTS_REPO sinon."""
    monkeypatch.delenv("INSPECTOR_WEIGHTS_REPO", raising=False)
    assert weights_repo() == DEFAULT_WEIGHTS_REPO == "Jihlrook/defect-inspector-weights"
    monkeypatch.setenv("INSPECTOR_WEIGHTS_REPO", "autre/depot")
    assert weights_repo() == "autre/depot"


def test_header_links_weights_repo_from_env(monkeypatch, offline):
    """Le lien de l'en-tête pointe vers le dépôt donné par l'environnement."""
    monkeypatch.setenv("INSPECTOR_WEIGHTS_REPO", "autre/depot")
    texts = _markdown_texts(app_module.build_demo())
    assert any("https://huggingface.co/autre/depot" in t for t in texts)
    assert not any("Jihlrook/defect-inspector-weights" in t for t in texts)


def test_footer_attribution_in_ui(offline):
    """Le pied de page cite MVTec AD avec la licence, et le lien vers le jeu de données."""
    footer = footer_markdown()
    assert footer.startswith("Images : ") and "CC BY-NC-SA 4.0" in footer
    assert "https://www.mvtec.com/company/research/datasets/mvtec-ad" in footer
    assert footer in _markdown_texts(app_module.build_demo())


def test_pipeline_ui_has_no_workflowbuilder_message(offline):
    """L'onglet Pipeline n'affiche aucun message interne sur gradio_workflowbuilder."""
    demo = _pipeline_demo()
    assert not any("gradio_workflowbuilder" in t for t in _markdown_texts(demo))
    labels = [str(getattr(b, "label", "")) for b in demo.blocks.values()]
    assert not any("workflowbuilder" in s for s in labels)


def test_pipeline_json_accordion_closed(offline):
    """Le JSON du graphe est dans un accordéon « Voir le JSON » fermé par défaut."""
    accordions = [b for b in _pipeline_demo().blocks.values() if isinstance(b, gr.Accordion)]
    assert [a.label for a in accordions] == ["Voir le JSON"]
    assert accordions[0].open is False


def test_pipeline_gallery_fills_image_and_category(monkeypatch, tmp_path, offline):
    """La galerie existe avec un vrai exemple ; son clic est privé et remplit image et catégorie."""
    (tmp_path / "carpet").mkdir()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(tmp_path / "carpet" / "x.png")
    monkeypatch.setattr(common, "EXAMPLES_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "category_names", lambda: ["carpet"])
    demo = _pipeline_demo()

    galleries = [b for b in demo.blocks.values() if isinstance(b, gr.Gallery)]
    images = [b for b in demo.blocks.values() if isinstance(b, gr.Image) and b.label == "Image de test"]
    categories = [b for b in demo.blocks.values() if isinstance(b, gr.Dropdown) and b.label == "Catégorie MVTec"]
    assert len(galleries) == 1 and len(images) == 1 and len(categories) == 1
    gallery, image, category = galleries[0], images[0], categories[0]
    assert len(gallery.value) == 1 and "x.png" in str(gallery.value[0])

    selects = [fn for fn in demo.fns.values() if any(t[0] == gallery._id and t[1] == "select" for t in fn.targets)]
    assert len(selects) == 1
    assert selects[0].api_visibility == "private"
    outputs = [o._id if hasattr(o, "_id") else o for o in selects[0].outputs]
    assert outputs == [image._id, category._id]


def test_pipeline_order_image_gallery_category_no_double_render(offline, monkeypatch, tmp_path):
    """Ordre image, galerie, catégorie dans la même colonne ; la liste n'apparaît qu'une fois."""
    (tmp_path / "carpet").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "carpet" / "x.png")
    monkeypatch.setattr(common, "EXAMPLES_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "category_names", lambda: ["carpet"])
    demo = _pipeline_demo()

    gallery = next(b for b in demo.blocks.values() if isinstance(b, gr.Gallery))
    image = next(b for b in demo.blocks.values() if isinstance(b, gr.Image) and b.label == "Image de test")
    category = next(b for b in demo.blocks.values() if isinstance(b, gr.Dropdown) and b.label == "Catégorie MVTec")

    containers = [b for b in demo.blocks.values() if hasattr(b, "children")]
    occurrences = sum(sum(1 for c in b.children if c is category) for b in containers)
    assert occurrences == 1

    column = next(b for b in containers if gallery in b.children)
    kids = column.children
    # render() range la liste dans un gr.Form (enveloppe de Gradio) : on cherche ce conteneur dans la colonne.
    holder = next(c for c in kids if c is category or category in getattr(c, "children", []))
    assert kids.index(image) < kids.index(gallery) < kids.index(holder)


def test_no_public_api_with_pipeline_gallery(monkeypatch, tmp_path, offline):
    """Aucun événement public, galerie comprise."""
    (tmp_path / "carpet").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "carpet" / "x.png")
    monkeypatch.setattr(common, "EXAMPLES_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "category_names", lambda: ["carpet"])
    demo = app_module.build_demo()
    exposed = [fn.name for fn in demo.fns.values() if fn.fn and fn.api_visibility != "private"]
    assert exposed == []
