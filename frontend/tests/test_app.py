"""Tests de l'assemblage de l'UI : aucun endpoint public, exemples rangés par catégorie."""
from app.app import FOOTER_LINKS, build_demo


def test_no_public_api():
    """Aucun événement n'est appelable via l'API Gradio : le GPU ne sert qu'à l'UI."""
    demo = build_demo()
    exposed = [fn.name for fn in demo.fns.values() if fn.fn and fn.api_visibility != "private"]
    assert exposed == []
    assert demo.get_api_info()["named_endpoints"] == {}
    assert "api" not in FOOTER_LINKS


def test_example_rows(tmp_path, monkeypatch):
    """Un sous-dossier par catégorie : l'exemple règle aussi la catégorie."""
    from app import common
    from app.tabs import inspection

    (tmp_path / "screw").mkdir()
    (tmp_path / "screw" / "good_000.png").write_bytes(b"")
    (tmp_path / "screw" / "notes.txt").write_bytes(b"")
    (tmp_path / "loose.png").write_bytes(b"")                 # hors dossier de catégorie
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x.png").write_bytes(b"")           # dossier inconnu
    monkeypatch.setattr(common, "EXAMPLES_DIR", tmp_path)
    assert inspection.example_rows is common.example_rows
    assert common.example_rows() == [[str(tmp_path / "screw" / "good_000.png"), "screw"]]
