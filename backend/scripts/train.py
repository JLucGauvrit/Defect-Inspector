"""Entraîne un détecteur pour une ou plusieurs catégories MVTec AD.

    python scripts/train.py --model patchcore --categories metal_nut screw
    python scripts/train.py --model yolo11n --categories metal_nut,carpet --batch-size 4

Chaque modèle a son script, `scripts/train_<module>.py`, qui expose :

    train(category: str, batch_size: int) -> pathlib.Path

La fonction n'utilise que train/ et val/ (jamais le holdout : `inspector.data.splits`), écrit les
poids sous `$INSPECTOR_WEIGHTS_DIR/<modèle>/<catégorie>/`, calibre le seuil sur val (F1 maximal)
puis écrit meta.json en dernier (`inspector.weights.write_meta`). Elle renvoie le dossier des poids.

La taille de batch est petite par défaut : en prod, la carte est partagée avec llama.cpp.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

## Dossier backend/ ; src/ et scripts/ sont ajoutés au chemin d'import.
BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "src"))
sys.path.insert(0, str(BACKEND / "scripts"))

from inspector.data import splits  # noqa: E402

## Nom du modèle (registre et dossier de poids) -> module d'entraînement dans scripts/.
TRAINERS = {
    "patchcore": "train_patchcore",
    "efficientad": "train_efficientad",
    "yolo11n": "train_yolo",
    "clipstral": "train_clipstral",
}
## Taille de batch par défaut (GPU partagé).
DEFAULT_BATCH_SIZE = 4


def parse_categories(values: list[str]) -> list[str]:
    """!Accepte `a b`, `a,b` ou un mélange ; retire les doublons en gardant l'ordre."""
    out: list[str] = []
    for v in values:
        for c in v.split(","):
            c = c.strip()
            if c and c not in out:
                out.append(c)
    return out


def main(argv: list[str] | None = None) -> int:
    """!Vérifie les catégories (découpage et données présents) puis entraîne le modèle sur chacune.
    @param argv arguments de la ligne de commande (sys.argv si None).
    @return 0 si tout s'est entraîné, 2 si le module d'entraînement du modèle n'existe pas encore.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, choices=sorted(TRAINERS))
    p.add_argument("--categories", nargs="+", required=True, metavar="CAT",
                   help="catégories (séparées par des espaces ou des virgules), avec un découpage "
                        "dans configs/splits/")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                   help=f"taille de batch (défaut {DEFAULT_BATCH_SIZE})")
    args = p.parse_args(argv)

    categories = parse_categories(args.categories)
    known = splits.split_categories()
    unknown = [c for c in categories if c not in known]
    if unknown:
        p.error(f"catégorie(s) sans découpage : {', '.join(unknown)} (disponibles : {', '.join(known)})")
    if args.batch_size < 1:
        p.error("--batch-size doit être >= 1")
    missing = [c for c in categories if not splits.train_images(c)]
    if missing:
        p.error(f"données absentes pour {', '.join(missing)} sous {splits.data_dir() / 'mvtec'} : "
                "lance make data")

    try:
        trainer = importlib.import_module(TRAINERS[args.model])
    except ModuleNotFoundError as exc:
        if exc.name == TRAINERS[args.model]:
            print(f"Entraînement de {args.model} pas encore disponible "
                  f"(scripts/{TRAINERS[args.model]}.py absent).", file=sys.stderr)
            return 2
        raise
    for category in categories:
        print(f"== {args.model} / {category} (batch {args.batch_size})", flush=True)
        t0 = time.perf_counter()
        out = trainer.train(category, batch_size=args.batch_size)
        print(f"   poids : {out} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
