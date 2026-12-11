"""Enregistrement des détecteurs au démarrage de l'API."""
from __future__ import annotations

import logging
import os

log = logging.getLogger("inspector")


def setup() -> None:
    """Remplit le registre : détecteurs factices si `INSPECTOR_FAKE=1`, sinon ceux de `inspector.detectors`
    qui ont des poids (voir `inspector.detectors.register_available`)."""
    if os.environ.get("INSPECTOR_FAKE") == "1":
        from inspector.core.fake import register_fakes

        register_fakes()
        log.warning("INSPECTOR_FAKE=1 : détecteurs factices, aucune valeur n'est réelle.")
        return
    from inspector.detectors import register_available

    names = register_available()
    if not names:
        log.warning("Aucun détecteur enregistré (poids absents) : lance make train.")
