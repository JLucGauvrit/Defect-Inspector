"""Tests des briques partagées de app/common.py : noms d'affichage, exemples et galerie."""
from types import SimpleNamespace

import gradio as gr
import numpy as np
import pytest
from gradio import helpers
from PIL import Image

from app import common


def _png(path, color):
    """Écrit une petite image PNG unie à `path`, en créant le dossier parent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 3), color).save(path)


def test_display_name_known():
    """Un identifiant connu donne son nom d'affichage."""
    assert common.display_name("patchcore") == "PatchCore"
    assert common.display_name("efficientad") == "EfficientAD"
    assert common.display_name("yolo11n") == "YOLO11n"
    assert common.display_name("clipstral") == "Clipstral"


def test_display_name_unknown_falls_back_to_raw_name():
    """Un identifiant inconnu est rendu tel quel."""
    assert common.display_name("nouveau_modele") == "nouveau_modele"


def test_display_name_empty():
    """None ou chaîne vide donnent une chaîne vide."""
    assert common.display_name("") == ""
    assert common.display_name(None) == ""


def test_load_example_returns_image_and_category_of_clicked_row(tmp_path):
    """L'image et la catégorie viennent de la ligne `evt.index`, pas de la première."""
    _png(tmp_path / "screw" / "a.png", (255, 0, 0))
    _png(tmp_path / "bottle" / "b.png", (0, 0, 255))
    rows = [[str(tmp_path / "screw" / "a.png"), "screw"], [str(tmp_path / "bottle" / "b.png"), "bottle"]]

    img, cat = common.load_example(rows, SimpleNamespace(index=1))

    assert cat == "bottle"
    assert img.dtype == np.uint8
    assert img.shape == (3, 4, 3)
    assert img[0, 0].tolist() == [0, 0, 255]


def test_example_gallery_none_without_examples(tmp_path, monkeypatch):
    """Sans exemple, rien n'est créé et la fonction renvoie None."""
    monkeypatch.setattr(common, "EXAMPLES_DIR", tmp_path)
    with gr.Blocks():
        image = gr.Image()
        category = gr.Dropdown(["screw"])
        assert common.example_gallery(["screw"], image, category) is None


def test_example_gallery_returns_gallery_with_examples(tmp_path, monkeypatch):
    """Avec des exemples, une galerie non interactive est renvoyée, et son clic est câblé correctement."""
    _png(tmp_path / "screw" / "good_000.png", (10, 10, 10))
    monkeypatch.setattr(common, "EXAMPLES_DIR", tmp_path)
    with gr.Blocks() as demo:
        image = gr.Image()
        category = gr.Dropdown(["screw"])
        gallery = common.example_gallery(["screw"], image, category)
    assert isinstance(gallery, gr.Gallery)
    assert gallery.interactive is False

    # L'unique événement créé : privé, sorties [image, category], SelectData injecté.
    events = [f for f in demo.fns.values() if f.fn is not None and f.fn.__name__ == "_pick"]
    assert len(events) == 1
    ev = events[0]
    assert ev.api_visibility == "private"
    assert ev.outputs == [image, category]
    inputs, _, ev_idx, _ = helpers.special_args(
        ev.fn, [], None, gr.SelectData(gallery, {"index": 0, "value": None, "selected": True}))
    assert ev_idx == 0
    img, cat = ev.fn(*inputs)
    assert cat == "screw"
    assert img.dtype == np.uint8


def test_load_example_missing_file_raises_gradio_error(tmp_path):
    """Un fichier d'exemple absent donne une gr.Error lisible, pas une exception brute."""
    rows = [[str(tmp_path / "absent.png"), "screw"]]
    with pytest.raises(gr.Error):
        common.load_example(rows, SimpleNamespace(index=0))
