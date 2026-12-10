from app.app import FOOTER_LINKS, build_demo


def test_no_public_api():
    """Aucun événement n'est appelable via l'API Gradio : le GPU ne sert qu'à l'UI."""
    demo = build_demo()
    exposed = [fn.name for fn in demo.fns.values() if fn.fn and fn.api_visibility != "private"]
    assert exposed == []
    assert demo.get_api_info()["named_endpoints"] == {}
    assert "api" not in FOOTER_LINKS
