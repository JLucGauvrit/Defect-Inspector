"""Enregistrement des détecteurs au démarrage de l'API."""
from __future__ import annotations

import logging
import os

log = logging.getLogger("inspector")


def setup() -> None:
    """Remplit le registre : détecteurs factices si `INSPECTOR_FAKE=1`, sinon `inspector.detectors`."""
    if os.environ.get("INSPECTOR_FAKE") == "1":
        from inspector.core.fake import register_fakes

        register_fakes()
        log.warning("INSPECTOR_FAKE=1 : détecteurs factices, aucune valeur n'est réelle.")
        return
    try:
        import inspector.detectors  # noqa: F401  (les détecteurs s'enregistrent à l'import)
    except ImportError:
        log.warning("Aucun module inspector.detectors trouvé : registre vide.")
