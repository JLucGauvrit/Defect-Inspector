"""!Entraînement de YOLO11n (Ultralytics, licence AGPL-3.0) pour une catégorie MVTec AD.

    python scripts/train.py --model yolo11n --categories metal_nut

Étapes :

1. `build_dataset` : jeu YOLO construit à partir des seules images défectueuses de **val**
   (`splits.items(cat, "val")`, avec masque), jamais du holdout. Chaque composante connexe d'un
   masque devient une boîte (`inspector.detectors.yolo.mask_to_boxes`), une classe par type de
   défaut. Découpage 80/20 YOLO-train / YOLO-val, stratifié par type, graine fixe. Écrit sous
   `<INSPECTOR_DATA_DIR>/yolo/<cat>/`.
2. Entraînement depuis `yolo11n.pt` (téléchargé une fois sous `$TORCH_HOME/ultralytics/`), sorties
   d'Ultralytics dans un dossier temporaire ; `best.pt` est copié dans le dossier des poids.
3. Calibration du seuil (F1 maximal) sur YOLO-val + toutes les images saines de val. Biais
   assumé : les autres images défectueuses de val ont servi à l'entraînement et sont exclues, et
   `best.pt` est choisi sur YOLO-val (mAP) ; le seuil et les métriques sont donc un peu optimistes.
   Ce biais est écrit dans meta.json (`calibration_set`).
4. `meta.json` en dernier.
"""
from __future__ import annotations

import json
import logging
import os
import random
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

## Dossier backend/ ; src/ est ajouté au chemin d'import s'il n'y est pas.
BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND / "src") not in sys.path:
    sys.path.insert(0, str(BACKEND / "src"))

from inspector import calibration, weights  # noqa: E402
from inspector.data import splits  # noqa: E402
from inspector.detectors import base, yolo  # noqa: E402

log = logging.getLogger("inspector")

## Nom du modèle (registre et dossier de poids).
MODEL = yolo.YoloDetector.name
## Modèle de départ, pré-entraîné sur COCO (téléchargé à l'entraînement seulement).
BASE_MODEL = "yolo11n.pt"
## Nombre maximal d'époques : quelques dizaines d'images par catégorie, une époque est courte.
EPOCHS = 100
## Arrêt anticipé : époques sans amélioration de la fitness (mAP) sur YOLO-val.
PATIENCE = 30
## Taille d'entrée du réseau (côté de l'image carrée), enregistrée dans meta.json.
IMAGE_SIZE = yolo.IMAGE_SIZE
## Part des images défectueuses de val réservée à YOLO-val (et à la calibration).
VAL_FRACTION = 0.2
## Graine du découpage YOLO-train / YOLO-val et de l'entraînement.
SEED = 0
## Processus de chargement des données (le service train a 2 Go de mémoire partagée).
WORKERS = 2
## Augmentations à corriger par catégorie. metal_nut : le défaut « flip » est un écrou retourné,
## un miroir horizontal fabriquerait des écrous retournés étiquetés comme un autre défaut.
AUGMENT_OVERRIDES: dict[str, dict[str, float]] = {"metal_nut": {"fliplr": 0.0}}
## Description du biais de calibration, recopiée dans meta.json.
CALIBRATION_NOTE = ("Seuil calibré sur YOLO-val (20 % des images défectueuses de val, jamais vues à "
                    "l'entraînement mais utilisées pour choisir best.pt) et toutes les images saines "
                    "de val. Les 80 % restants des défauts de val ont servi à l'entraînement : "
                    "métriques et seuil légèrement optimistes, à confirmer sur le holdout.")


@dataclass(frozen=True)
class YoloDataset:
    """!Jeu YOLO construit pour une catégorie."""

    ## Dossier du jeu (images/, labels/, data.yaml, sources.json).
    root: Path
    ## Fichier de description lu par Ultralytics.
    yaml: Path
    ## Types de défaut, dans l'ordre des indices de classe.
    classes: list[str]
    ## Images de val utilisées pour l'entraînement YOLO.
    train: list[splits.Item]
    ## Images de val utilisées pour la validation YOLO et la calibration.
    val: list[splits.Item]


def dataset_dir(category: str) -> Path:
    """!Dossier du jeu YOLO d'une catégorie : `<INSPECTOR_DATA_DIR>/yolo/<cat>/`."""
    return splits.data_dir() / "yolo" / category


def base_model_path() -> Path:
    """!Emplacement du modèle de départ, hors du dossier courant (`$TORCH_HOME/ultralytics/`)."""
    return Path(os.environ.get("TORCH_HOME") or tempfile.gettempdir()) / "ultralytics" / BASE_MODEL


def split_defects(defects: list[splits.Item], val_fraction: float = VAL_FRACTION,
                  seed: int = SEED) -> tuple[list[splits.Item], list[splits.Item]]:
    """!Découpe les images défectueuses en YOLO-train / YOLO-val, par type de défaut.

    Un type d'au moins deux images en donne au moins une à YOLO-val.

    @param defects images défectueuses de val.
    @param val_fraction part destinée à YOLO-val.
    @param seed graine du tirage.
    @return (YOLO-train, YOLO-val), chacun trié par chemin.
    """
    rng = random.Random(seed)
    train, val = [], []
    for defect in sorted({it.defect for it in defects}):
        group = sorted((it for it in defects if it.defect == defect), key=lambda it: str(it.path))
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_fraction)) if len(group) >= 2 else 0
        val += group[:n_val]
        train += group[n_val:]
    return sorted(train, key=lambda it: str(it.path)), sorted(val, key=lambda it: str(it.path))


def _write_split(items: list[splits.Item], subset: str, root: Path, classes: list[str]) -> dict[str, str]:
    """Copie les images d'un sous-ensemble et écrit leurs étiquettes ; renvoie {nom écrit: source}."""
    from PIL import Image

    images, labels = root / "images" / subset, root / "labels" / subset
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    sources = {}
    for it in items:
        if it.mask is None or not it.mask.is_file():
            raise FileNotFoundError(f"masque absent pour {it.path} (attendu : {it.mask})")
        with Image.open(it.path) as im:
            width, height = im.size
        with Image.open(it.mask) as m:
            mask = np.asarray(m)
        if mask.shape[:2] != (height, width):
            raise ValueError(f"{it.mask} : taille {mask.shape[:2]} différente de l'image ({height}, {width})")
        name = f"{it.defect}_{it.path.stem}"
        boxes = yolo.mask_to_boxes(mask)
        if not boxes:
            # Toutes les composantes sont sous MIN_COMPONENT_AREA : la plus grande est gardée, sinon
            # l'image défectueuse deviendrait un exemple de fond.
            boxes = yolo.mask_to_boxes(mask, keep_largest=True)
            log.warning("%s : aucune composante de masque >= %d px, %s", it.path, yolo.MIN_COMPONENT_AREA,
                        "plus grande composante gardée" if boxes else "masque vide, image sans boîte")
        lines = yolo.yolo_label_lines(boxes, classes.index(it.defect), width, height)
        (labels / f"{name}.txt").write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        shutil.copyfile(it.path, images / f"{name}{it.path.suffix.lower()}")
        sources[f"{subset}/{name}"] = str(it.path)
    return sources


def build_dataset(category: str, out: Path | None = None, val_fraction: float = VAL_FRACTION,
                  seed: int = SEED) -> YoloDataset:
    """!Construit le jeu YOLO d'une catégorie à partir des images défectueuses de val.

    Le dossier est refait à chaque appel. Aucune image saine ni du holdout n'y est écrite.

    @param out dossier de sortie, `dataset_dir(category)` par défaut.
    @return description du jeu construit.
    @throws ValueError aucune image défectueuse, ou trop peu pour un YOLO-val.
    @throws HoldoutLeakError une image du holdout aurait été écrite (garde-fou).
    """
    defects = [it for it in splits.items(category, "val") if it.is_defect]
    if not defects:
        raise ValueError(f"{category} : aucune image défectueuse dans val")
    train, val = split_defects(defects, val_fraction, seed)
    if not train or not val:
        raise ValueError(f"{category} : trop peu d'images défectueuses dans val ({len(defects)}) "
                         "pour séparer YOLO-train et YOLO-val")
    splits.assert_no_holdout([it.path for it in train + val], category)
    classes = sorted({it.defect for it in defects})

    root = Path(out) if out is not None else dataset_dir(category)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    sources = {**_write_split(train, "train", root, classes), **_write_split(val, "val", root, classes)}
    splits.assert_no_holdout(sources.values(), category)
    (root / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    # JSON est du YAML valide : pas besoin de pyyaml.
    data = {"path": str(root.resolve()), "train": "images/train", "val": "images/val", "names": classes}
    yaml_path = root / "data.yaml"
    yaml_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return YoloDataset(root, yaml_path, classes, train, val)


def calibration_items(category: str, dataset: YoloDataset) -> list[splits.Item]:
    """!Ensemble de calibration : YOLO-val et toutes les images saines de val (aucune vue à l'entraînement).
    @throws HoldoutLeakError garde-fou.
    """
    good = [it for it in splits.items(category, "val") if not it.is_defect]
    out = list(dataset.val) + good
    splits.assert_no_holdout([it.path for it in out], category)
    return out


def auroc(scores, labels) -> float | None:
    """!Aire sous la courbe ROC (statistique de Mann-Whitney, ex aequo comptés pour moitié).
    @return None s'il manque des images saines ou défectueuses.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if not n_pos or not n_neg:
        return None
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score_items(category: str, path: Path, items: list[splits.Item]) -> list[float]:
    """!Scores du détecteur (confiance maximale) sur des images, avec les poids de `path`."""
    from PIL import Image

    det = yolo.YoloDetector()
    det.load()
    state = det._load_category(category, path)
    try:
        scores = []
        for it in items:
            with Image.open(it.path) as im:
                image = np.asarray(im.convert("RGB"))
            scores.append(float(np.clip(det._infer(state, image, category)[0], 0.0, 1.0)))
        return scores
    finally:
        del state
        det.unload()


def _metric(metrics: dict, key: str) -> float | None:
    """!@return la métrique `key` d'Ultralytics en float, ou None si elle est absente."""
    v = (metrics or {}).get(key)
    return None if v is None else float(v)


def train(category: str, batch_size: int) -> Path:
    """!Entraîne YOLO11n pour une catégorie, calibre le seuil puis écrit meta.json.
    @param category catégorie MVTec (avec un découpage commité).
    @param batch_size taille de batch.
    @return dossier des poids (`best.pt`, `meta.json`).
    """
    dataset = build_dataset(category)
    print(f"   jeu YOLO : {len(dataset.train)} train / {len(dataset.val)} val, classes {dataset.classes} "
          f"({dataset.root})", flush=True)

    yolo.disable_telemetry()  # avant tout usage de YOLO
    import ultralytics
    from ultralytics import YOLO, settings

    start = base_model_path()
    start.parent.mkdir(parents=True, exist_ok=True)
    out = weights.model_dir(MODEL, category)
    out.mkdir(parents=True, exist_ok=True)
    (out / weights.META).unlink(missing_ok=True)  # poids incomplets tant que meta.json n'est pas réécrit

    with tempfile.TemporaryDirectory(prefix="yolo-runs-") as runs:
        # Dossiers par défaut d'Ultralytics relatifs au cwd : redirigés pour que rien n'y atterrisse
        # (téléchargement d'un modèle par une vérification interne, sorties d'entraînement).
        settings.update({"weights_dir": str(start.parent), "runs_dir": runs})
        model = YOLO(str(start))
        model.train(data=str(dataset.yaml), epochs=EPOCHS, patience=PATIENCE, imgsz=IMAGE_SIZE,
                    batch=batch_size, workers=WORKERS, seed=SEED, deterministic=True, project=runs,
                    name=category, exist_ok=True, plots=False, verbose=False,
                    **AUGMENT_OVERRIDES.get(category, {}))
        best = Path(model.trainer.best)
        if not best.is_file():
            raise RuntimeError(f"{category} : Ultralytics n'a pas produit {best}")
        yolo_metrics = dict(model.trainer.metrics or {})
        tmp = out / (yolo.WEIGHTS_FILE + ".part")
        shutil.copyfile(best, tmp)
        os.replace(tmp, out / yolo.WEIGHTS_FILE)
        del model
    base.free_cuda()

    calib = calibration_items(category, dataset)
    labels = [it.is_defect for it in calib]
    scores = score_items(category, out, calib)
    threshold, f1 = calibration.best_f1_threshold(scores, labels)
    n_defect = sum(labels)
    weights.write_meta(
        MODEL, category, library="ultralytics", library_version=ultralytics.__version__,
        threshold=threshold,
        val_metrics={"f1": f1, "auroc_image": auroc(scores, labels),
                     "map50": _metric(yolo_metrics, "metrics/mAP50(B)"),
                     "map50_95": _metric(yolo_metrics, "metrics/mAP50-95(B)")},
        extra={"image_size": IMAGE_SIZE, "base_model": BASE_MODEL, "epochs": EPOCHS,
               "classes": dataset.classes, "conf_min": yolo.CONF_MIN,
               "min_component_area": yolo.MIN_COMPONENT_AREA,
               "augment_overrides": AUGMENT_OVERRIDES.get(category, {}),
               "yolo_dataset": {"train": len(dataset.train), "val": len(dataset.val),
                                "val_fraction": VAL_FRACTION, "seed": SEED},
               "calibration_set": {"images": len(calib), "defect": n_defect, "good": len(calib) - n_defect,
                                   "biased": True, "note": CALIBRATION_NOTE},
               "license": "AGPL-3.0"})
    return out
