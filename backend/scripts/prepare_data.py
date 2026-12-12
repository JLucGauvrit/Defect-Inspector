"""Prépare MVTec AD depuis le dépôt Hugging Face Voxel51/mvtec-ad (export FiftyOne).

    python scripts/prepare_data.py --categories metal_nut screw carpet

1. Télécharge samples.json, puis uniquement les images et masques des catégories demandées.
2. Les range au format MVTec standard dans <INSPECTOR_DATA_DIR>/mvtec/<cat>/ (lu par Anomalib).
3. Coupe le test en val / holdout (graine fixe, stratifié par défaut) : configs/splits/<cat>.json.
   Un découpage existant est relu, jamais refait sans --resplit.
4. Affiche le nombre d'images par split et par type de défaut.
5. Copie 2 images saines et 3 défectueuses du holdout dans frontend/app/examples/<cat>/.

Idempotent : ce qui est déjà en place n'est ni retéléchargé ni réécrit.
INSPECTOR_DATA_DIR vaut <dépôt>/data par défaut (ignoré par git).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

## Dossier backend/ (ajouté au chemin d'import pour `inspector`, sans installation).
BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "src"))

from inspector.data import mvtec  # noqa: E402

## Catégories acceptées par --categories : les 15 de MVTec AD.
CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]


def main(argv: list[str] | None = None) -> int:
    """!Télécharge les images manquantes, installe l'arborescence MVTec, puis écrit découpages et exemples.

    Un découpage déjà commité est relu tel quel, sauf avec --resplit.
    @param argv arguments de la ligne de commande (sys.argv si None).
    @return code de sortie (0).
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--categories", nargs="+", required=True, choices=CATEGORIES, metavar="CAT",
                   help=f"catégories MVTec ({', '.join(CATEGORIES)})")
    p.add_argument("--seed", type=int, default=mvtec.SEED, help="graine du découpage val / holdout")
    p.add_argument("--resplit", action="store_true", help="refaire le découpage même s'il existe")
    p.add_argument("--revision", default="main", help="révision du dépôt Hugging Face")
    p.add_argument("--splits-dir", type=Path, default=BACKEND / "configs" / "splits")
    p.add_argument("--examples-dir", type=Path, default=BACKEND.parent / "frontend" / "app" / "examples",
                   help="dossier des exemples Gradio (ignoré s'il n'existe pas)")
    args = p.parse_args(argv)

    data_dir = Path(os.environ.get("INSPECTOR_DATA_DIR") or BACKEND.parent / "data").resolve()
    raw_dir = data_dir / "raw" / "voxel51-mvtec-ad"
    root = data_dir / "mvtec"
    categories = sorted(set(args.categories))
    print(f"Données : {data_dir}")

    samples_json = mvtec.download_meta(raw_dir, args.revision)
    samples = mvtec.parse_samples(json.loads(samples_json.read_text(encoding="utf-8")), categories)
    todo = mvtec.missing(samples, root)
    if todo:
        print(f"{len(todo)} image(s) à télécharger sur {len(samples)}")
        mvtec.download(todo, raw_dir, args.revision)
        mvtec.install(todo, raw_dir, root)
    else:
        print(f"{len(samples)} images déjà en place")
    mvtec.copy_meta(raw_dir, root)

    for category in categories:
        split = mvtec.load_or_create_split(args.splits_dir / f"{category}.json", samples, category,
                                           args.seed, args.resplit)
        print()
        print(mvtec.summary(samples, split))
        if args.examples_dir.parent.is_dir():
            files = mvtec.copy_examples(mvtec.pick_examples(split), root / category,
                                        args.examples_dir / category)
            print(f"  exemples : {', '.join(f.name for f in files)}")
    if not args.examples_dir.parent.is_dir():
        print(f"\nExemples non copiés : {args.examples_dir.parent} n'existe pas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
