"""!Accès en lecture aux données préparées et au découpage val / holdout.

Les images sont sous `<INSPECTOR_DATA_DIR>/mvtec/<cat>/` (voir `inspector.data.mvtec`) et le
découpage dans `configs/splits/<cat>.json`. Règle du projet : le holdout ne sert qu'au benchmark
final (`scripts/evaluate.py`). Entraînement et calibration n'utilisent que `train` et `val`, et
vérifient leurs fichiers avec `assert_no_holdout`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from inspector.data.mvtec import GOOD

## Racine du back (dossier qui contient configs/).
BACKEND = Path(__file__).resolve().parents[3]
## Extensions d'images reconnues.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")


class SplitMissingError(LookupError):
    """!Catégorie sans découpage commité (message destiné à l'utilisateur)."""


class HoldoutLeakError(RuntimeError):
    """!Une image du holdout a été passée à l'entraînement ou à la calibration."""


@dataclass(frozen=True)
class Item:
    """!Une image de test (val ou holdout) et sa vérité terrain."""

    ## Chemin absolu de l'image.
    path: Path
    ## "good" ou type de défaut.
    defect: str
    ## Chemin absolu du masque, None pour une image saine.
    mask: Path | None

    @property
    def is_defect(self) -> bool:
        """!True pour une image défectueuse."""
        return self.defect != GOOD


def data_dir() -> Path:
    """!Racine des données : `INSPECTOR_DATA_DIR`, sinon `data/` à la racine du dépôt."""
    return Path(os.environ.get("INSPECTOR_DATA_DIR") or BACKEND.parent / "data")


def splits_dir() -> Path:
    """!Dossier des découpages : `INSPECTOR_SPLITS_DIR`, sinon `configs/splits/` du back."""
    return Path(os.environ.get("INSPECTOR_SPLITS_DIR") or BACKEND / "configs" / "splits")


def category_root(category: str) -> Path:
    """!Dossier MVTec d'une catégorie (train/, test/, ground_truth/)."""
    return data_dir() / "mvtec" / category


def split_categories() -> list[str]:
    """!Catégories qui ont un découpage commité, triées."""
    d = splits_dir()
    return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []


def load_split(category: str) -> dict:
    """!Découpage d'une catégorie.
    @throws SplitMissingError catégorie sans découpage (préparer les données d'abord).
    """
    p = splits_dir() / f"{category}.json"
    if not p.is_file():
        raise SplitMissingError(f"Catégorie {category!r} sans découpage ({p.name} absent) : "
                                f"lance make data. Disponibles : {split_categories()}")
    return json.loads(p.read_text(encoding="utf-8"))


def _mask_for(category: str, rel: str) -> Path:
    """!Chemin du masque de vérité terrain d'une image défectueuse (convention MVTec).
    @param category catégorie MVTec.
    @param rel chemin relatif de l'image, par exemple test/scratch/003.png.
    @return `ground_truth/<défaut>/<nom>_mask.png` sous la racine de la catégorie.
    """
    r = Path(rel)
    return category_root(category) / "ground_truth" / r.parent.name / f"{r.stem}_mask.png"


def items(category: str, subset: str) -> list[Item]:
    """!Images de `val` ou `holdout`, triées par défaut puis par nom.
    @param category catégorie MVTec.
    @param subset "val" ou "holdout".
    @throws ValueError subset inconnu.
    """
    if subset not in ("val", "holdout"):
        raise ValueError(f"subset inconnu : {subset!r} (val ou holdout)")
    split = load_split(category)
    root = category_root(category)
    return [Item(root / rel, defect, None if defect == GOOD else _mask_for(category, rel))
            for defect in sorted(split[subset]) for rel in split[subset][defect]]


def train_images(category: str) -> list[Path]:
    """!Images saines d'entraînement (`train/good/`), triées."""
    d = category_root(category) / "train" / GOOD
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if d.is_dir() else []


def holdout_paths(category: str) -> set[Path]:
    """!Chemins absolus résolus de toutes les images du holdout d'une catégorie."""
    return {it.path.resolve() for it in items(category, "holdout")}


def assert_no_holdout(paths, category: str) -> None:
    """!Garde-fou : refuse toute image du holdout dans un ensemble d'entraînement ou de calibration.
    @param paths chemins des images utilisées.
    @param category catégorie MVTec dont le holdout est vérifié.
    @throws HoldoutLeakError au moins une image appartient au holdout.
    """
    holdout = holdout_paths(category)
    leaked = sorted(str(p) for p in paths if Path(p).resolve() in holdout)
    if leaked:
        raise HoldoutLeakError(f"{category} : {len(leaked)} image(s) du holdout utilisées "
                               f"hors benchmark, par ex. {leaked[0]}")
