"""Benchmark final des détecteurs sur le holdout MVTec AD, écrit dans results/benchmark.json.

    python scripts/evaluate.py
    python scripts/evaluate.py --models patchcore yolo11n --categories metal_nut,screw

Le registre est rempli comme au démarrage de l'API (`inspector.detectors.register_available` : seuls
les détecteurs qui ont des poids). Chaque détecteur est évalué sur chaque catégorie qui a des poids
(`meta.json`) et un découpage, avec les seules images du holdout (`inspector.data.splits`) : ni val
ni train n'entrent dans les métriques. Le fichier écrit suit le schéma lu par `inspector.benchmark`.

Métriques d'une catégorie :

- AUROC image : `Result.score` contre le verdict attendu (sain ou défaut) ;
- AUROC pixel : heatmaps et masques ramenés à PIXEL_SIZE x PIXEL_SIZE, tous les pixels du holdout
  de la catégorie ensemble ; null sans heatmap ou si un masque manque ;
- F1 de la classe défaut au seuil calibré sur val (`threshold` de meta.json, jamais recalibré) ;
- latence : moyenne de `Result.latency_ms`, les WARMUP premières images de la catégorie exclues.

Ligne d'un modèle : AUROC et F1 sont la moyenne des catégories évaluées, null si l'une d'elles
n'est pas calculable (une moyenne partielle ne serait pas comparable d'un modèle à l'autre). La
latence est la moyenne de toutes les mesures gardées. `per_category` donne l'AUROC image de chaque
catégorie (null si non calculable). Aucune valeur n'est inventée : une métrique impossible vaut null.

Le fichier est réécrit avec les seuls modèles évalués, sauf : `--merge` garde les lignes des autres
modèles, et un modèle en échec garde toujours sa ligne précédente (avec un avertissement). Si tous
les modèles échouent, le fichier n'est pas touché.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

## Dossier backend/ ; src/ est ajouté au chemin d'import.
BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "src"))

from inspector import benchmark, weights  # noqa: E402
from inspector.core import registry  # noqa: E402
from inspector.data import splits  # noqa: E402
from inspector.detectors import register_available  # noqa: E402

## Nom du dataset écrit dans chaque ligne (filtre « Dataset » de l'onglet Benchmark).
DATASET = "MVTec AD"
## Images de chauffe exclues de la latence, au début de chaque catégorie.
WARMUP = 5
## Côté des heatmaps et masques pour l'AUROC pixel (mémoire bornée, comme la résolution des modèles).
PIXEL_SIZE = 256
## Métrique donnée par `per_category` (celle qu'affiche l'onglet Benchmark).
PER_CATEGORY_METRIC = "auroc_image"


def auroc(scores, labels) -> float | None:
    """!Aire sous la courbe ROC (statistique de Mann-Whitney, ex aequo comptés pour moitié).
    @param scores scores, plus haut = plus anormal.
    @param labels 1 (ou True) pour la classe positive.
    @return AUROC dans [0, 1], None si l'une des deux classes est absente.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    if s.size != y.size:
        raise ValueError("scores et labels doivent avoir la même taille")
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if not n_pos or not n_neg:
        return None
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def f1_at(scores, labels, threshold) -> float | None:
    """!F1 de la classe défaut à un seuil donné (verdict : score >= seuil).
    @param scores scores d'anomalie dans [0, 1].
    @param labels 1 (ou True) pour une image défectueuse.
    @param threshold seuil calibré sur val, ou None.
    @return F1, None sans seuil ou sans aucune image défectueuse.
    """
    if threshold is None:
        return None
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    if s.size != y.size:
        raise ValueError("scores et labels doivent avoir la même taille")
    if not y.any():
        return None
    pred = s >= float(threshold)
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    return 2 * tp / (2 * tp + fp + fn)


def mean_or_none(values) -> float | None:
    """!Moyenne stricte.
    @param values valeurs, éventuellement None.
    @return la moyenne, None si la liste est vide ou contient un None.
    """
    values = list(values)
    if not values or any(v is None for v in values):
        return None
    return float(np.mean(values))


def threshold_of(model: str, category: str) -> float | None:
    """!Seuil calibré sur val, lu dans meta.json.
    @param model nom du modèle.
    @param category catégorie MVTec.
    @return le seuil, None s'il est absent ou invalide.
    """
    t = weights.read_meta(model, category).get("threshold")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0.0 <= float(t) <= 1.0:
        return None
    return float(t)


def load_image(path: Path) -> np.ndarray:
    """!Lit une image comme l'API (RGB, uint8).
    @param path chemin de l'image.
    @return tableau HxWx3 uint8.
    @throws FileNotFoundError image absente (données à préparer).
    """
    from PIL import Image

    if not path.is_file():
        raise FileNotFoundError(f"image absente : {path} (lance make data)")
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _small_map(heatmap: np.ndarray) -> np.ndarray:
    """!Heatmap ramenée à PIXEL_SIZE x PIXEL_SIZE (bilinéaire).
    @param heatmap carte HxW float.
    @return carte float32 carrée.
    """
    from PIL import Image

    h = np.ascontiguousarray(np.asarray(heatmap, dtype=np.float32).squeeze())
    if h.shape != (PIXEL_SIZE, PIXEL_SIZE):
        h = np.asarray(Image.fromarray(h).resize((PIXEL_SIZE, PIXEL_SIZE), Image.BILINEAR),
                       dtype=np.float32)
    return h


def _small_mask(item: splits.Item) -> np.ndarray | None:
    """!Masque de vérité terrain à PIXEL_SIZE x PIXEL_SIZE (plus proche voisin).
    @param item image du holdout.
    @return masque booléen, vide pour une image saine, None si le masque d'un défaut manque.
    """
    from PIL import Image

    if item.mask is None:
        return np.zeros((PIXEL_SIZE, PIXEL_SIZE), dtype=bool)
    if not item.mask.is_file():
        return None
    with Image.open(item.mask) as m:
        return np.asarray(m.convert("L").resize((PIXEL_SIZE, PIXEL_SIZE), Image.NEAREST)) > 127


def holdout_items(category: str) -> list[splits.Item]:
    """!Images du holdout d'une catégorie, vérifiées disjointes de val.
    @param category catégorie MVTec.
    @return les images du holdout.
    @throws ValueError découpage corrompu (une image à la fois dans val et holdout).
    """
    holdout = splits.items(category, "holdout")
    val = {it.path.resolve() for it in splits.items(category, "val")}
    shared = [it.path for it in holdout if it.path.resolve() in val]
    if shared:
        raise ValueError(f"{category} : {len(shared)} image(s) à la fois dans val et holdout, "
                         f"par ex. {shared[0]} (découpage à refaire)")
    return holdout


def _hardware(device) -> str | None:
    """!@return "gpu" pour un périphérique CUDA, "cpu" pour le CPU, None si inconnu."""
    if device is None:
        return None
    d = str(device).lower()
    return "gpu" if d.startswith("cuda") else "cpu" if d == "cpu" else None


def evaluate_category(detector, model: str, category: str) -> dict:
    """!Évalue un détecteur chargé sur le holdout d'une catégorie.
    @param detector détecteur déjà chargé (`load()` appelé).
    @param model nom du modèle (dossier des poids).
    @param category catégorie MVTec.
    @return métriques de la catégorie (null quand non calculables), latences gardées et matériel.
    """
    items = holdout_items(category)
    labels = np.array([it.is_defect for it in items], dtype=bool)
    scores, maps, latencies = [], [], []
    for it in items:
        r = detector.predict(load_image(it.path), category)
        scores.append(float(r.score))
        latencies.append(float(r.latency_ms))
        maps.append(None if r.heatmap is None else _small_map(r.heatmap))

    pixel = None
    if items and all(m is not None for m in maps):
        masks = [_small_mask(it) for it in items]
        if all(m is not None for m in masks):
            pixel = auroc(np.stack(maps), np.stack(masks))
    kept = latencies[WARMUP:]
    threshold = threshold_of(model, category)
    return {"auroc_image": auroc(scores, labels) if items else None,
            "auroc_pixel": pixel,
            "f1": f1_at(scores, labels, threshold) if items else None,
            "latency_ms": float(np.mean(kept)) if kept else None,
            "threshold": threshold,
            "n_images": len(items), "n_defect": int(labels.sum()),
            "hardware": _hardware(getattr(detector, "device", None)),
            "_latencies": kept}


def evaluate_model(name: str, categories: list[str], log=print) -> tuple[dict, dict]:
    """!Évalue un détecteur du registre sur plusieurs catégories, une à la fois.

    Le détecteur est chargé puis déchargé autour de chaque catégorie : `CategoryDetector` garde un
    modèle par catégorie servie, toutes les catégories ensemble pourraient épuiser la VRAM.
    `unload()` est appelé même si `load()` échoue à mi-chemin.
    @param name nom du modèle dans le registre.
    @param categories catégories à évaluer (poids et découpage présents).
    @param log fonction d'affichage de la progression.
    @return (ligne au schéma de `inspector.benchmark`, détail par catégorie).
    """
    detector = registry.get(name)
    detail: dict[str, dict] = {}
    for category in categories:
        try:
            detector.load()
            m = evaluate_category(detector, name, category)
        finally:
            detector.unload()
        detail[category] = m
        log(f"   {name} / {category} : {m['n_images']} images, AUROC image {_fmt(m['auroc_image'])}, "
            f"AUROC pixel {_fmt(m['auroc_pixel'])}, F1 {_fmt(m['f1'])}, "
            f"latence {_fmt(m['latency_ms'], 1)} ms ({m['hardware']})")

    kept = [x for m in detail.values() for x in m.pop("_latencies")]
    devices = {m["hardware"] for m in detail.values()}
    if len(devices) > 1:
        log(f"   {name} : matériel différent selon la catégorie ({sorted(map(str, devices))}), hardware null")
    row = {"model": name,
           "family": getattr(detector, "family", None),
           "dataset": DATASET,
           "hardware": devices.pop() if len(devices) == 1 else None,
           "auroc_image": _round(mean_or_none(m["auroc_image"] for m in detail.values())),
           "auroc_pixel": _round(mean_or_none(m["auroc_pixel"] for m in detail.values())),
           "f1": _round(mean_or_none(m["f1"] for m in detail.values())),
           "latency_ms": _round(float(np.mean(kept)) if kept else None, 2),
           "needs_defect_images": getattr(detector, "needs_defect_images", None),
           "per_category": {c: _round(m[PER_CATEGORY_METRIC]) for c, m in detail.items()}}
    for m in detail.values():
        for k in ("auroc_image", "auroc_pixel", "f1"):
            m[k] = _round(m[k])
        m["latency_ms"] = _round(m["latency_ms"], 2)
    return row, detail


def _round(x: float | None, digits: int = 4) -> float | None:
    """!Arrondit pour l'affichage dans le JSON ; None reste None."""
    return None if x is None else round(float(x), digits)


def _fmt(x: float | None, digits: int = 3) -> str:
    """!Valeur lisible pour la progression ; « n/a » pour une métrique non calculable."""
    return "n/a" if x is None else f"{x:.{digits}f}"


def _names(values: list[str] | None) -> list[str]:
    """!Accepte `a b`, `a,b` ou un mélange ; retire les doublons en gardant l'ordre."""
    out: list[str] = []
    for v in values or []:
        for c in v.split(","):
            c = c.strip()
            if c and c not in out:
                out.append(c)
    return out


def _read_previous(path: Path) -> tuple[list[dict], dict] | None:
    """!Lignes et détail d'un fichier de benchmark existant.
    @param path fichier à relire.
    @return (lignes, détail par modèle), ([], {}) si le fichier n'existe pas, None s'il est illisible.
    """
    if not path.is_file():
        return [], {}
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    rows = old.get("rows") if isinstance(old, dict) else old
    if not isinstance(rows, list):
        return None
    details = old.get("details") if isinstance(old, dict) else None
    return ([r for r in rows if isinstance(r, dict) and r.get("model")],
            details if isinstance(details, dict) else {})


def write_benchmark(path: Path, rows: list[dict], details: dict, merge: bool,
                    failed: list[str] | tuple = ()) -> None:
    """!Écrit le fichier de benchmark (remplacement atomique).

    Les lignes déjà présentes dans le fichier sont gardées pour les modèles en échec (toujours, avec
    un avertissement : un échec ne doit pas effacer un résultat précédent) et, avec `merge`, pour tous
    les modèles non évalués. Un fichier existant illisible est remplacé, avec un avertissement.
    @param path fichier de sortie.
    @param rows lignes des modèles évalués.
    @param details détail par modèle puis par catégorie.
    @param merge True : garde les lignes des autres modèles déjà présentes dans le fichier.
    @param failed modèles dont l'évaluation a échoué.
    """
    out_rows, out_details = list(rows), dict(details)
    if merge or failed:
        previous = _read_previous(path)
        if previous is None:
            print(f"Attention : {path} existant illisible (JSON invalide), remplacé sans en garder aucune "
                  "ligne.", file=sys.stderr)
            previous = [], {}
        old_rows, old_details = previous
        done = {r["model"] for r in rows}
        keep = {r["model"] for r in old_rows if r["model"] not in done and (merge or r["model"] in failed)}
        for m in sorted(keep & set(failed)):
            print(f"Attention : {m} en échec, sa ligne précédente est gardée telle quelle.", file=sys.stderr)
        out_rows = [r for r in old_rows if r["model"] in keep] + out_rows
        out_details = {k: v for k, v in old_details.items() if k in keep} | out_details
    data = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "subset": "holdout", "per_category_metric": PER_CATEGORY_METRIC,
            "pixel_size": PIXEL_SIZE, "warmup_images": WARMUP,
            "rows": out_rows, "details": out_details}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    """!Évalue les détecteurs disponibles sur le holdout et écrit le benchmark.
    @param argv arguments de la ligne de commande (sys.argv si None).
    @return 0 si tout a été évalué, 1 si rien n'est évaluable ou si un modèle a échoué.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", metavar="MODEL",
                   help="modèles à évaluer (espaces ou virgules) ; défaut : tous ceux qui ont des poids")
    p.add_argument("--categories", nargs="+", metavar="CAT",
                   help="catégories à évaluer (espaces ou virgules) ; défaut : toutes celles qui ont des poids")
    p.add_argument("--output", type=Path, default=None,
                   help="fichier écrit (défaut : INSPECTOR_BENCHMARK_PATH, sinon results/benchmark.json)")
    p.add_argument("--merge", action="store_true",
                   help="garde les lignes des modèles non évalués déjà présentes dans le fichier")
    args = p.parse_args(argv)
    output = args.output or benchmark._path()

    available = register_available()
    if not available:
        print(f"Aucun détecteur disponible (aucun poids sous {weights.weights_dir()}) : lance make train.",
              file=sys.stderr)
        return 1
    models = _names(args.models) or available
    unknown = [m for m in models if m not in available]
    if unknown:
        p.error(f"modèle(s) sans poids ou inconnus : {', '.join(unknown)} (disponibles : {', '.join(available)})")

    wanted = _names(args.categories)
    with_split = set(splits.split_categories())
    plan: dict[str, list[str]] = {}
    for m in models:
        cats = [c for c in weights.categories_with_weights(m) if c in with_split and (not wanted or c in wanted)]
        if cats:
            plan[m] = cats
        else:
            print(f"{m} : aucune catégorie avec poids et découpage"
                  f"{' parmi ' + ', '.join(wanted) if wanted else ''}, ignoré", file=sys.stderr)
    if not plan:
        print("Rien à évaluer : aucun poids (meta.json) pour ces modèles et catégories sous "
              f"{weights.weights_dir()}. Lance make train.", file=sys.stderr)
        return 1

    rows, details, failed = [], {}, []
    for m, cats in plan.items():
        print(f"== {m} : holdout de {', '.join(cats)}", flush=True)
        try:
            row, detail = evaluate_model(m, cats, log=lambda s: print(s, flush=True))
        except Exception as exc:  # un modèle en échec ne doit pas perdre les résultats des autres
            print(f"   {m} : échec de l'évaluation ({type(exc).__name__} : {exc}), aucune nouvelle ligne",
                  file=sys.stderr)
            failed.append(m)
            continue
        rows.append(row)
        details[m] = detail
    if rows:
        write_benchmark(output, rows, details, args.merge, failed)
        print(f"Benchmark écrit : {output} ({len(rows)} modèle(s))")
    return 1 if failed or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
