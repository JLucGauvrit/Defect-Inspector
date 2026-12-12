"""!Détecteur YOLO11n : détection supervisée de boîtes de défauts (Ultralytics).

Licence : Ultralytics est distribué sous AGPL-3.0. Servir ce détecteur à des utilisateurs
distants impose de leur donner accès au code source du service (ou de prendre une licence
Enterprise Ultralytics).

Fonctionnement :

- entraînement (`scripts/train_yolo.py`) : un jeu YOLO est construit à partir des seules images
  défectueuses de **val** (jamais le holdout) ; chaque composante connexe d'un masque devient une
  boîte (`mask_to_boxes`), avec une classe par type de défaut ; le modèle part de `yolo11n.pt` ;
- inférence : seul `best.pt` du dossier des poids est lu. Le score est la confiance maximale des
  boîtes (0 sans boîte) ; pas de heatmap ; les boîtes rendues sont celles dont la confiance
  atteint le seuil calibré, en pixels de l'image d'origine.

Le module n'importe ultralytics que dans `_setup()`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from inspector import weights
from inspector.detectors.base import CategoryDetector

## Surface minimale (en pixels) d'une composante connexe de masque pour devenir une boîte. En
## dessous, c'est du bruit d'annotation : 64 px, soit un carré de 8x8, environ 0,006 % d'une
## image MVTec de 1024x1024.
MIN_COMPONENT_AREA = 64
## Taille d'entrée par défaut (côté de l'image carrée vue par le réseau), si meta.json n'en donne pas.
IMAGE_SIZE = 640
## Confiance minimale demandée à Ultralytics : basse pour que le score reste continu (calibration).
CONF_MIN = 0.01
## Fichier des poids dans le dossier d'une catégorie.
WEIGHTS_FILE = "best.pt"


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    """Segments de pixels allumés d'une ligne, (début, fin incluse)."""
    padded = np.concatenate(([False], row, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def mask_to_boxes(mask: np.ndarray, min_area: int = MIN_COMPONENT_AREA,
                  keep_largest: bool = False) -> list[tuple[int, int, int, int]]:
    """!Boîtes englobantes des composantes connexes (8-connexité) d'un masque binaire.

    Étiquetage par segments de ligne et union-find : numpy seul, sans scipy ni OpenCV.

    @param mask masque HxW (bool ou entier : tout pixel non nul est un défaut), ou HxWxC.
    @param min_area surface minimale d'une composante, en pixels ; les plus petites sont ignorées.
    @param keep_largest si aucune composante n'atteint `min_area`, garder quand même la plus grande
           (une image défectueuse n'est alors jamais sans boîte, sauf masque vide).
    @return boîtes (x1, y1, x2, y2) en pixels, x2 et y2 exclus, triées par (y1, x1).
    @throws ValueError masque qui n'est pas en 2 dimensions.
    """
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m.max(axis=2)
    if m.ndim != 2:
        raise ValueError(f"masque de forme inattendue : {m.shape}")
    m = m > 0

    parent: list[int] = []

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    runs: list[tuple[int, int, int]] = []  # (ligne, début, fin incluse)
    previous: list[tuple[int, int, int]] = []  # segments de la ligne précédente : (début, fin, indice)
    for y in range(m.shape[0]):
        current = []
        for a, b in _runs(m[y]):
            idx = len(runs)
            runs.append((y, a, b))
            parent.append(idx)
            for pa, pb, pidx in previous:
                if pa <= b + 1 and a <= pb + 1:  # contact, diagonales comprises
                    ra, rb = find(idx), find(pidx)
                    if ra != rb:
                        parent[ra] = rb
            current.append((a, b, idx))
        previous = current

    comps: dict[int, list[int]] = {}  # racine -> [x1, y1, x2, y2, surface]
    for idx, (y, a, b) in enumerate(runs):
        c = comps.setdefault(find(idx), [a, y, b + 1, y + 1, 0])
        c[0], c[1] = min(c[0], a), min(c[1], y)
        c[2], c[3] = max(c[2], b + 1), max(c[3], y + 1)
        c[4] += b - a + 1
    kept = [c for c in comps.values() if c[4] >= min_area]
    if not kept and keep_largest and comps:
        kept = [max(comps.values(), key=lambda c: c[4])]
    return sorted(((x1, y1, x2, y2) for x1, y1, x2, y2, _ in kept), key=lambda b: (b[1], b[0]))


def yolo_label_lines(boxes, class_id: int, width: int, height: int) -> list[str]:
    """!Lignes d'un fichier d'étiquettes YOLO (`classe cx cy w h`, coordonnées normalisées dans [0, 1]).
    @param boxes boîtes (x1, y1, x2, y2) en pixels, x2 et y2 exclus.
    @param class_id indice de la classe (type de défaut).
    @param width largeur de l'image en pixels.
    @param height hauteur de l'image en pixels.
    @return une ligne par boîte.
    """
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def disable_telemetry() -> None:
    """!Coupe l'envoi de statistiques anonymes d'Ultralytics, à appeler AVANT `from ultralytics import YOLO`.

    `ultralytics.utils.events` crée à son import un objet `events` dont l'état actif est figé d'après
    le réglage `sync` (vrai par défaut, et YOLO_CONFIG_DIR est un tmpfs en prod, donc vrai à chaque
    démarrage). Le réglage est donc mis à False d'abord (`ultralytics.utils` n'importe pas YOLO),
    puis `events.enabled` est forcé à False au cas où le module aurait déjà été importé.
    """
    try:
        from ultralytics.utils import SETTINGS
    except ImportError:
        return
    try:
        if SETTINGS.get("sync"):
            SETTINGS.update({"sync": False})
    except OSError:
        pass  # fichier de réglages non inscriptible : events.enabled est forcé ci-dessous
    try:
        from ultralytics.utils.events import events

        events.enabled = False
    except (ImportError, AttributeError):
        pass


def _to_numpy(t) -> np.ndarray:
    """Tenseur torch (ou tableau) vers numpy."""
    return t.cpu().numpy() if hasattr(t, "cpu") else np.asarray(t)


class YoloDetector(CategoryDetector):
    """!YOLO11n entraîné par catégorie sur les images défectueuses de val (Ultralytics, AGPL-3.0)."""

    ## Nom dans le registre et dossier des poids.
    name = "yolo11n"
    ## Famille d'approche affichée dans l'UI.
    family = "Détection supervisée"
    ## Entraîné sur les images défectueuses de val (boîtes tirées des masques).
    needs_defect_images = True

    def __init__(self) -> None:
        """!Crée le détecteur sans importer ultralytics (import fait par `_setup()`)."""
        super().__init__()
        ## Classe `ultralytics.YOLO`, importée par `_setup()`.
        self._yolo_cls = None

    def _setup(self) -> None:
        """!Importe ultralytics (configuration sous YOLO_CONFIG_DIR, /tmp/ultralytics dans l'image)."""
        disable_telemetry()  # avant l'import de YOLO
        from ultralytics import YOLO

        self._yolo_cls = YOLO

    def _load_category(self, category: str, path) -> dict[str, Any]:
        """!Charge `best.pt` et la taille d'entrée enregistrée dans meta.json (s'il existe déjà).
        @return {"model": YOLO, "imgsz": int}.
        """
        path = Path(path)
        imgsz = IMAGE_SIZE
        meta = path / weights.META
        if meta.is_file():
            imgsz = int(json.loads(meta.read_text(encoding="utf-8")).get("image_size") or IMAGE_SIZE)
        state = {"model": self._yolo_cls(str(path / WEIGHTS_FILE), task="detect"), "imgsz": imgsz}
        # Préchauffage : Ultralytics ne construit son prédicteur (transfert sur le GPU, fusion des
        # couches, passe à vide) qu'au premier predict(). Fait ici, hors de la latence mesurée.
        self._predict(state, np.zeros((imgsz, imgsz, 3), np.uint8))
        return state

    def _predict(self, state: dict[str, Any], bgr: np.ndarray):
        """Appel unique à Ultralytics (mêmes réglages pour le préchauffage et l'inférence)."""
        return state["model"].predict(bgr, conf=CONF_MIN, imgsz=state["imgsz"], device=self.device,
                                      verbose=False)[0]

    def _infer(self, state: dict[str, Any], image: np.ndarray, category: str):
        """!Prédit les boîtes ; score = confiance maximale, 0 sans boîte.

        Ultralytics lit un tableau numpy comme une image BGR (convention OpenCV) : l'image RGB est
        retournée sur l'axe des canaux. Les boîtes renvoyées sont déjà dans le repère de l'image
        d'origine.
        """
        res = self._predict(state, np.ascontiguousarray(np.asarray(image)[..., ::-1]))
        xyxy = _to_numpy(res.boxes.xyxy).reshape(-1, 4)
        conf = _to_numpy(res.boxes.conf).reshape(-1)
        if conf.size == 0:
            return 0.0, None, []
        keep = self.threshold(category)
        boxes = [(float(x1), float(y1), float(x2), float(y2), float(c))
                 for (x1, y1, x2, y2), c in zip(xyxy, conf) if c >= keep]
        boxes.sort(key=lambda b: -b[4])
        return float(conf.max()), None, boxes

    def _release(self) -> None:
        """!Rien à libérer hors de `_models` (la classe YOLO n'est pas un modèle chargé)."""
