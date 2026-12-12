"""!MVTec AD depuis l'export FiftyOne du dépôt Hugging Face Voxel51/mvtec-ad.

Le dépôt n'est pas lisible par `datasets.load_dataset()` (une seule colonne image, sans labels) :
on lit `samples.json`, on télécharge uniquement les fichiers des catégories demandées, puis on les
range au format MVTec standard, lu directement par le datamodule MVTec d'Anomalib :

```
<racine>/<cat>/train/good/<nom>.png
<racine>/<cat>/test/<défaut>/<nom>.png
<racine>/<cat>/ground_truth/<défaut>/<nom>_mask.png
```

L'export ne contient que `train` (images saines) et `test`. Le test est coupé en deux, de façon
reproductible et stratifiée par type de défaut : `val` (réglage des seuils, images de défauts pour
les détecteurs supervisés) et `holdout` (benchmark final, jamais vu par aucun modèle).

Données : MVTec AD, MVTec Software GmbH, licence CC BY-NC-SA 4.0 (usage non commercial).
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

## Dépôt Hugging Face (export FiftyOne) d'où viennent les images.
REPO_ID = "Voxel51/mvtec-ad"
## Étiquette des images sans défaut.
GOOD = "good"
## Graine du découpage val / holdout.
SEED = 0
## Part de chaque type de défaut du test envoyée en validation (arrondi inférieur).
VAL_FRACTION = 0.5
## Fichiers du dépôt toujours téléchargés : index des images et attribution.
META_FILES = ("samples.json", "license.txt", "readme.txt")

## FiftyOne dédoublonne les noms en ajoutant `-<n>` : 003-93.png est le 003.png d'origine.
_DEDUP_SUFFIX = re.compile(r"-\d+$")


@dataclass(frozen=True)
class Sample:
    """!Une image de l'export FiftyOne et sa place dans l'arborescence MVTec."""

    ## Catégorie MVTec (bottle, screw, ...).
    category: str
    ## "train" ou "test".
    split: str
    ## "good" ou type de défaut.
    defect: str
    ## Chemin de l'image dans le dépôt Hugging Face.
    filepath: str
    ## Chemin du masque dans le dépôt, None pour une image saine.
    mask_path: str | None
    ## Nom MVTec sans extension (003).
    name: str

    @property
    def rel_path(self) -> str:
        """!Chemin de l'image relatif au dossier de la catégorie (test/bent/003.png)."""
        return f"{self.split}/{self.defect}/{self.name}{Path(self.filepath).suffix.lower()}"

    @property
    def mask_rel_path(self) -> str | None:
        """!Chemin du masque relatif au dossier de la catégorie, None pour une image saine."""
        if self.mask_path is None:
            return None
        return f"ground_truth/{self.defect}/{self.name}_mask.png"


def _original_names(stems: list[str]) -> list[str]:
    """Noms d'origine (suffixe FiftyOne retiré) ; noms FiftyOne gardés s'il y a collision."""
    names = [_DEDUP_SUFFIX.sub("", s) for s in stems]
    if len(set(names)) == len(names):
        return names
    if len(set(stems)) == len(stems):
        return stems
    raise ValueError(f"noms d'images en double : {sorted(s for s, n in Counter(stems).items() if n > 1)}")


def parse_samples(raw: dict, categories: Iterable[str] | None = None) -> list[Sample]:
    """!Lit le contenu de samples.json.

    @param raw contenu JSON de samples.json (clé "samples").
    @param categories catégories à garder ; toutes si None.
    @return les images, triées par catégorie, split, défaut et nom.
    @throws ValueError catégorie demandée absente, split inconnu, image d'entraînement défectueuse
            ou image défectueuse sans masque.
    """
    wanted = set(categories) if categories is not None else None
    groups: dict[tuple[str, str, str], list[tuple[str, str | None]]] = defaultdict(list)
    for s in raw["samples"]:
        category = s["category"]["label"]
        if wanted is not None and category not in wanted:
            continue
        split, defect = s["split"], s["defect"]["label"]
        mask = (s.get("defect_mask") or {}).get("mask_path")
        if split not in ("train", "test"):
            raise ValueError(f"{s['filepath']} : split inconnu {split!r}")
        if split == "train" and defect != GOOD:
            raise ValueError(f"{s['filepath']} : image d'entraînement défectueuse ({defect})")
        if defect != GOOD and not mask:
            raise ValueError(f"{s['filepath']} : image défectueuse sans masque")
        groups[(category, split, defect)].append((s["filepath"], mask if defect != GOOD else None))

    found = {k[0] for k in groups}
    if wanted is not None and wanted - found:
        raise ValueError(f"catégories absentes de samples.json : {sorted(wanted - found)}")

    samples = []
    for (category, split, defect), items in groups.items():
        names = _original_names([Path(fp).stem for fp, _ in items])
        samples += [Sample(category, split, defect, fp, mask, name)
                    for (fp, mask), name in zip(items, names)]
    return sorted(samples, key=lambda s: (s.category, s.split, s.defect, s.name))


def make_split(samples: Iterable[Sample], category: str, seed: int = SEED,
               val_fraction: float = VAL_FRACTION) -> dict:
    """!Coupe le test d'une catégorie en val / holdout, stratifié par type de défaut.

    Le tirage ne dépend que de la graine, de la catégorie, du défaut et des noms d'images :
    pas de l'ordre de samples.json.

    @param samples images (toutes catégories acceptées).
    @param category catégorie à découper.
    @param seed graine du tirage.
    @param val_fraction part de chaque défaut envoyée en val (arrondi inférieur).
    @return {"category", "source", "seed", "val_fraction", "val", "holdout"} ; val et holdout
            associent chaque défaut à la liste triée des chemins relatifs à la catégorie.
    @throws ValueError aucune image de test pour la catégorie.
    """
    by_defect: dict[str, list[str]] = defaultdict(list)
    for s in samples:
        if s.category == category and s.split == "test":
            by_defect[s.defect].append(s.rel_path)
    if not by_defect:
        raise ValueError(f"{category} : aucune image de test")
    val, holdout = {}, {}
    for defect in sorted(by_defect):
        paths = sorted(by_defect[defect])
        random.Random(f"{seed}/{category}/{defect}").shuffle(paths)
        n_val = int(len(paths) * val_fraction)
        val[defect], holdout[defect] = sorted(paths[:n_val]), sorted(paths[n_val:])
    return {"category": category, "source": REPO_ID, "seed": seed, "val_fraction": val_fraction,
            "val": val, "holdout": holdout}


def check_split(split: dict, samples: Iterable[Sample]) -> None:
    """!Vérifie qu'un découpage couvre exactement le test de sa catégorie, sans recouvrement.

    @throws ValueError découpage incohérent avec samples.json.
    """
    category = split["category"]
    test = {s.rel_path for s in samples if s.category == category and s.split == "test"}
    val = {p for paths in split["val"].values() for p in paths}
    holdout = {p for paths in split["holdout"].values() for p in paths}
    if val & holdout:
        raise ValueError(f"{category} : {len(val & holdout)} image(s) à la fois en val et en holdout")
    if val | holdout != test:
        raise ValueError(f"{category} : le découpage ne correspond plus à samples.json "
                         f"({len(test - val - holdout)} absente(s), {len((val | holdout) - test)} en trop)")


def load_or_create_split(path: Path, samples: list[Sample], category: str, seed: int = SEED,
                         resplit: bool = False) -> dict:
    """!Relit le découpage enregistré, ou le crée et l'enregistre s'il n'existe pas.

    @param path fichier JSON du découpage (`configs/splits/<cat>.json`).
    @param samples échantillons lus par `parse_samples`.
    @param category catégorie MVTec.
    @param seed graine du découpage, utilisée seulement s'il est créé.
    @param resplit True pour recréer le découpage même s'il existe.
    @return le découpage, vérifié par check_split.
    """
    if path.exists() and not resplit:
        split = json.loads(path.read_text(encoding="utf-8"))
    else:
        split = make_split(samples, category, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(split, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    check_split(split, samples)
    return split


def _replace(src: Path, dst: Path, attempts: int = 8) -> None:
    """Renommage atomique ; sous Windows, réessaie si un autre processus (antivirus,
    indexeur) tient encore le fichier qui vient d'être écrit."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * 2 ** attempt)


def _discard(path: Path) -> None:
    """Supprime un fichier brut déjà rangé ; un fichier verrouillé reste, sans conséquence."""
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        pass


def missing(samples: Iterable[Sample], root: Path) -> list[Sample]:
    """!Images dont le fichier ou le masque n'est pas encore à sa place sous root."""
    out = []
    for s in samples:
        cat = root / s.category
        if not (cat / s.rel_path).exists() or (s.mask_rel_path and not (cat / s.mask_rel_path).exists()):
            out.append(s)
    return out


def download_meta(raw_dir: Path, revision: str = "main") -> Path:
    """!Télécharge samples.json et les fichiers d'attribution s'ils manquent.

    @return chemin local de samples.json.
    """
    from huggingface_hub import hf_hub_download

    for f in META_FILES:
        if not (raw_dir / f).exists():
            hf_hub_download(REPO_ID, f, repo_type="dataset", revision=revision, local_dir=raw_dir)
    return raw_dir / "samples.json"


def download(samples: Iterable[Sample], raw_dir: Path, revision: str = "main", attempts: int = 3) -> None:
    """!Télécharge uniquement les images et masques listés (motifs exacts, allow_patterns).

    Une erreur d'E/S (réseau, ou sous Windows fichier verrouillé par l'antivirus pendant le
    renommage) relance le téléchargement : les fichiers déjà reçus ne sont pas retéléchargés.
    """
    from huggingface_hub import snapshot_download

    patterns = sorted({p for s in samples for p in (s.filepath, s.mask_path) if p})
    for attempt in range(1, attempts + 1):
        try:
            if patterns:
                # 4 requêtes en parallèle : au-delà, le Hub répond vite 429 aux clients anonymes.
                snapshot_download(REPO_ID, repo_type="dataset", revision=revision, local_dir=raw_dir,
                                  allow_patterns=patterns, max_workers=4)
            return
        except OSError as exc:
            if attempt == attempts:
                raise
            print(f"Téléchargement interrompu ({exc}), nouvelle tentative {attempt + 1}/{attempts}")


def install(samples: Iterable[Sample], raw_dir: Path, root: Path) -> None:
    """!Range les fichiers téléchargés au format MVTec sous root.

    Les images sont déplacées telles quelles. Les masques sont binarisés (0 / 255, niveaux de
    gris). Chaque fichier est écrit puis renommé : un arrêt brutal ne laisse pas de fichier partiel.
    """
    for s in samples:
        cat = root / s.category
        image = cat / s.rel_path
        if not image.exists():
            image.parent.mkdir(parents=True, exist_ok=True)
            tmp = image.with_name(image.name + ".part")
            shutil.copyfile(raw_dir / s.filepath, tmp)
            _replace(tmp, image)
        _discard(raw_dir / s.filepath)
        if s.mask_rel_path and not (cat / s.mask_rel_path).exists():
            mask = cat / s.mask_rel_path
            mask.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(raw_dir / s.mask_path) as m:
                binary = (np.asarray(m.convert("L")) > 0).astype(np.uint8) * 255
            tmp = mask.with_name(mask.name + ".part")
            Image.fromarray(binary).save(tmp, format="PNG")
            _replace(tmp, mask)
        if s.mask_path:
            _discard(raw_dir / s.mask_path)


def copy_meta(raw_dir: Path, root: Path) -> None:
    """!Copie la licence et le readme de MVTec AD à la racine du jeu préparé."""
    root.mkdir(parents=True, exist_ok=True)
    for f in META_FILES[1:]:
        if (raw_dir / f).exists():
            shutil.copyfile(raw_dir / f, root / f)


def pick_examples(split: dict, n_good: int = 2, n_defect: int = 3) -> list[str]:
    """!Exemples pour l'interface, pris dans le holdout : images saines puis défauts variés.

    Les défauts sont pris à tour de rôle dans l'ordre alphabétique des types, pour en montrer
    le plus possible.

    @return chemins relatifs à la catégorie, n_good sains puis n_defect défectueux (au plus).
    """
    holdout = split["holdout"]
    picked = list(holdout.get(GOOD, []))[:n_good]
    queues = [list(paths) for d, paths in sorted(holdout.items()) if d != GOOD]
    defects: list[str] = []
    while len(defects) < n_defect and any(queues):
        for q in queues:
            if q and len(defects) < n_defect:
                defects.append(q.pop(0))
    return picked + defects


def copy_examples(rel_paths: list[str], cat_root: Path, dest: Path) -> list[Path]:
    """!Copie les exemples dans dest sous le nom `<défaut>_<nom>.png` ; retire les anciens.

    @return fichiers présents dans dest après la copie.
    """
    dest.mkdir(parents=True, exist_ok=True)
    wanted = {f"{Path(p).parent.name}_{Path(p).name}": cat_root / p for p in rel_paths}
    for old in dest.glob("*.png"):
        if old.name not in wanted:
            old.unlink()
    for name, src in wanted.items():
        if not (dest / name).exists():
            shutil.copyfile(src, dest / name)
    return sorted(dest / n for n in wanted)


def summary(samples: Iterable[Sample], split: dict) -> str:
    """!Tableau texte : nombre d'images par type de défaut et par split (train, val, holdout)."""
    category = split["category"]
    train = Counter(s.defect for s in samples if s.category == category and s.split == "train")
    defects = sorted(set(train) | set(split["val"]) | set(split["holdout"]),
                     key=lambda d: (d != GOOD, d))
    rows = [(d, train.get(d, 0), len(split["val"].get(d, [])), len(split["holdout"].get(d, [])))
            for d in defects]
    rows.append(("total", *(sum(r[i] for r in rows) for i in (1, 2, 3))))
    width = max(len(r[0]) for r in rows) + 2
    lines = [category, f"  {'défaut':<{width}}{'train':>7}{'val':>7}{'holdout':>9}{'total':>7}"]
    lines += [f"  {d:<{width}}{t:>7}{v:>7}{h:>9}{t + v + h:>7}" for d, t, v, h in rows]
    return "\n".join(lines)
