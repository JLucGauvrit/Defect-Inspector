"""Utilitaires partagés par les onglets : rendu des images, erreurs, constantes."""
from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

from app.client import Result

log = logging.getLogger("inspector.app")

## Racine du front (dossier qui contient app/).
ROOT = Path(__file__).resolve().parent.parent
## Images d'exemple, un sous-dossier par catégorie (écrites par prepare_data.py).
EXAMPLES_DIR = ROOT / "app" / "examples"

## Les 15 catégories de MVTec AD.
MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]

## Dépôt du code, lien de l'en-tête.
GITHUB_URL = "https://github.com/JLucGauvrit/Defect-Inspector"
## Profil Hugging Face (poids publiés), lien de l'en-tête.
HF_URL = "https://huggingface.co/Jihlrook"


def category_dropdown(categories: list[str]) -> gr.Dropdown:
    """!Liste « Catégorie MVTec ».
    @param categories catégories renvoyées par GET /categories (`app.client.category_names`).
    """
    return gr.Dropdown(categories, value=categories[0] if categories else None, label="Catégorie MVTec")


def user_error(action: str, exc: Exception) -> gr.Error:
    """Journalise la trace côté serveur, renvoie un message court pour l'écran."""
    log.exception("%s a échoué", action)
    detail = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return gr.Error(f"{action} : {detail}", print_exception=False)


def ensure_rgb(image: np.ndarray | None) -> np.ndarray:
    """!Ramène l'image du composant Gradio en HxWx3 uint8 (niveaux de gris répliqués, canal alpha retiré).
    @param image image reçue de Gradio, ou None si rien n'a été chargé.
    @return image RGB contiguë.
    @throws gr.Error si aucune image n'a été chargée.
    """
    if image is None:
        raise gr.Error("Charge d'abord une image.", print_exception=False)
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return np.ascontiguousarray(img[..., :3].astype(np.uint8))


def _colormap(v: np.ndarray) -> np.ndarray:
    """Dégradé bleu nuit, violet, orange, jaune pour des valeurs dans [0, 1]."""
    anchors = np.array([[0, 0, 40], [90, 20, 120], [230, 90, 20], [255, 230, 80]], dtype=float)
    pos = np.linspace(0, 1, len(anchors))
    return np.stack([np.interp(v, pos, anchors[:, c]) for c in range(3)], axis=-1)


def _resized_heatmap(heatmap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """!Redimensionne une heatmap (interpolation bilinéaire, précision 8 bits).
    @param heatmap carte HxW dans [0, 1].
    @param size (largeur, hauteur) cible, ordre PIL.
    @return carte float32 dans [0, 1].
    """
    h = np.clip(np.asarray(heatmap, dtype=np.float32), 0, 1)
    img = Image.fromarray((h * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def draw_boxes(image: np.ndarray, boxes: list) -> np.ndarray:
    """!Dessine les boîtes en orange, avec leur confiance au-dessus.
    @param image image HxWx3 uint8.
    @param boxes boîtes (x1, y1, x2, y2, confiance) en pixels.
    @return une copie annotée de l'image.
    """
    pil = Image.fromarray(image)
    d = ImageDraw.Draw(pil)
    for x1, y1, x2, y2, conf in boxes:
        d.rectangle([x1, y1, x2, y2], outline=(255, 120, 0), width=3)
        d.text((x1 + 3, max(0, y1 - 12)), f"{conf:.2f}", fill=(255, 120, 0))
    return np.asarray(pil)


def overlay(image: np.ndarray, res: Result) -> np.ndarray:
    """Heatmap superposée et/ou boîtes ; image seule si le modèle ne fournit ni l'une ni l'autre."""
    out = image
    if res.heatmap is not None:
        h = _resized_heatmap(res.heatmap, (image.shape[1], image.shape[0]))
        alpha = (0.65 * h)[..., None]
        out = (image * (1 - alpha) + _colormap(h) * alpha).astype(np.uint8)
    if res.boxes:
        out = draw_boxes(out, res.boxes)
    return out


def mask_image(image: np.ndarray, res: Result, threshold: float) -> np.ndarray | None:
    """Masque binaire (blanc = zone au-dessus du seuil). None si aucune localisation."""
    h, w = image.shape[:2]
    if res.heatmap is not None:
        m = _resized_heatmap(res.heatmap, (w, h)) >= threshold
    elif res.boxes:
        m = np.zeros((h, w), dtype=bool)
        for x1, y1, x2, y2, _ in res.boxes:
            m[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = True
    else:
        return None
    return np.repeat((m * 255).astype(np.uint8)[..., None], 3, axis=-1)


def clamp01(x: float) -> float:
    """!@return `x` borné à [0, 1], en float Python."""
    return float(min(1.0, max(0.0, x)))


## Noms d'affichage des modèles, par identifiant de l'API.
DISPLAY_NAMES: dict[str, str] = {
    "patchcore": "PatchCore",
    "efficientad": "EfficientAD",
    "yolo11n": "YOLO11n",
    "clipstral": "Clipstral",
}


def display_name(name: str | None) -> str:
    """!Nom d'affichage d'un modèle, par exemple « PatchCore » pour `patchcore`.
    @param name identifiant du modèle ; None ou chaîne vide donnent une chaîne vide.
    @return le nom d'affichage, ou `name` tel quel s'il n'est pas connu.
    """
    if not name:
        return ""
    return DISPLAY_NAMES.get(name, name)


def example_rows(categories: list[str] | None = None) -> list[list[str]]:
    """!Exemples Gradio : [chemin, catégorie] pour chaque image de `app/examples/<cat>/`.

    Le nom du sous-dossier donne la catégorie ; une image hors d'un dossier de catégorie est ignorée.
    @param categories catégories proposées par la liste déroulante ; toutes celles de MVTec AD si None.
    @return une ligne par image, triées par chemin.
    """
    allowed = MVTEC_CATEGORIES if categories is None else categories
    files = sorted(p for p in EXAMPLES_DIR.glob("*/*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    return [[str(p), p.parent.name] for p in files if p.parent.name in allowed]


def load_example(rows: list[list[str]], evt: gr.SelectData) -> tuple[np.ndarray, str]:
    """!Charge l'exemple cliqué dans la galerie : image RGB et catégorie de sa ligne.
    @param rows lignes `[chemin, catégorie]` affichées dans la galerie (voir example_rows).
    @param evt événement de sélection Gradio ; `evt.index` désigne la ligne cliquée.
    @return (image HxWx3 uint8, catégorie de la ligne).
    @throws gr.Error si le fichier d'exemple est absent ou illisible.
    """
    path, cat = rows[evt.index]
    try:
        with Image.open(path) as im:
            arr = np.array(im.convert("RGB"), dtype=np.uint8)
    except OSError as exc:
        raise user_error(f"Chargement de l'exemple {Path(path).name}", exc) from exc
    return arr, cat


def example_gallery(categories: list[str], image: gr.Image, category: gr.Dropdown,
                    label: str = "Exemples (MVTec AD, holdout)") -> gr.Gallery | None:
    """!Galerie de vignettes d'exemples : un clic remplit l'image et la catégorie.

    À appeler dans un `gr.Blocks` : la galerie est créée à l'endroit de l'appel.
    @param categories catégories proposées par la liste déroulante (les exemples des autres sont exclus).
    @param image composant image à remplir au clic.
    @param category liste déroulante à régler sur la catégorie de l'exemple cliqué.
    @param label titre de la galerie.
    @return la galerie créée, ou None s'il n'y a aucun exemple (rien n'est alors créé).
    """
    rows = example_rows(categories)
    if not rows:
        return None
    gallery = gr.Gallery(
        value=[(path, f"{cat} · {Path(path).stem}") for path, cat in rows],
        label=label,
        show_label=True,
        columns=6,
        height=180,
        allow_preview=False,
        interactive=False,
    )

    def _pick(evt: gr.SelectData) -> tuple[np.ndarray, str]:
        """Remplit l'image et la catégorie avec la vignette cliquée."""
        return load_example(rows, evt)

    gallery.select(_pick, None, [image, category], api_visibility="private")
    return gallery
