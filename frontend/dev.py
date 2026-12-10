"""Point d'entrée du rechargement auto : `gradio dev.py --demo-name demo`.

`gradio app/app.py` ne marche pas : gradio ajoute `app/` à sys.path et le
module `app` pointerait alors sur app/app.py au lieu du paquet.
"""
from app.app import FOOTER_LINKS, demo  # noqa: F401

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, footer_links=FOOTER_LINKS)
