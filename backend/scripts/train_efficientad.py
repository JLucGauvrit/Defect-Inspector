"""!Entraînement d'EfficientAD-S (anomalib 2.9.0) pour une catégorie MVTec, appelé par `scripts/train.py`.

Boucle d'entraînement en torch pur sur le modèle d'anomalib (`EfficientAdModel`), sans Lightning
ni datamodule : les listes d'images sont fournies explicitement (train/good pour l'apprentissage,
val pour les quantiles, la normalisation du score et le seuil), toutes vérifiées par
`splits.assert_no_holdout`. Rien n'est écrit dans le dossier courant.

Étapes, comme `anomalib.models.EfficientAd` :
1. professeur pré-entraîné (téléchargé une fois sous `TORCH_HOME/anomalib/pre_trained/efficientad`) ;
2. moyenne et écart-type des canaux du professeur sur train/good ;
3. `train_steps()` étapes avec un lot de 1 image saine et 1 image de pénalité ImageNette
   (téléchargée une fois sous `<INSPECTOR_DATA_DIR>/imagenette`), Adam, taux d'apprentissage
   divisé par 10 à 95 % des étapes ;
4. quantiles 90 % et 99,5 % des cartes sur les images saines de val ;
5. scores bruts de val : bornes de normalisation vers [0, 1], seuil F1 maximal ;
6. `efficientad.pt` puis `meta.json` en dernier.

Les téléchargements sont extraits dans un dossier `.part` renommé seulement une fois complet
(`fetch_dir`) : une extraction interrompue est refaite depuis zéro, jamais réutilisée.
"""
from __future__ import annotations

import os
import random
import shutil
import sys
import tempfile
from importlib import metadata
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND / "src") not in sys.path:
    sys.path.insert(0, str(BACKEND / "src"))

from inspector import calibration, weights  # noqa: E402
from inspector.data import splits  # noqa: E402
from inspector.detectors import efficientad as ead  # noqa: E402

## Nom du modèle (registre et dossier de poids).
MODEL = "efficientad"
## Étapes d'entraînement par défaut. Le papier en fait 70 000 (plusieurs heures) ; 10 000 étapes
## gardent l'essentiel de la qualité sur MVTec pour une durée raisonnable sur une RTX 2060.
DEFAULT_STEPS = 10_000
## Variable d'environnement qui remplace `DEFAULT_STEPS`.
STEPS_ENV = "INSPECTOR_EFFICIENTAD_STEPS"
## Taille de lot imposée par EfficientAD (papier et anomalib) : 1 image saine par étape.
TRAIN_BATCH_SIZE = 1
## Taux d'apprentissage d'Adam (valeur d'anomalib et du papier).
LR = 1e-4
## Décroissance des poids d'Adam (valeur d'anomalib et du papier).
WEIGHT_DECAY = 1e-5
## Fraction des étapes après laquelle le taux d'apprentissage est divisé par 10.
LR_DROP_AT = 0.95
## Graine des tirages (ordre des images, augmentations).
SEED = 0
## Processus de chargement des images de pénalité.
NUM_WORKERS = 2
## Affichage de la progression toutes les N étapes.
LOG_EVERY = 500
## Extensions des images ImageNette.
PENALTY_SUFFIXES = (".jpeg", ".jpg", ".png")
## Nombre minimal d'images d'un ImageNette complet (imagenette2 : 9 469 en train + 3 925 en val).
IMAGENETTE_MIN_IMAGES = 13_000


def train_steps() -> int:
    """!Nombre d'étapes : `INSPECTOR_EFFICIENTAD_STEPS`, sinon `DEFAULT_STEPS`.
    @throws ValueError valeur non entière ou < 1.
    """
    raw = os.environ.get(STEPS_ENV)
    steps = int(raw) if raw else DEFAULT_STEPS
    if steps < 1:
        raise ValueError(f"{STEPS_ENV} doit être >= 1 (reçu {raw!r})")
    return steps


def imagenette_dir() -> Path:
    """!Dossier du jeu de pénalité : `<INSPECTOR_DATA_DIR>/imagenette` (jamais le dossier courant)."""
    return splits.data_dir() / "imagenette"


def pretrained_dir() -> Path:
    """!Cache des poids pré-entraînés du professeur : `TORCH_HOME/anomalib/pre_trained`.

    anomalib utiliserait `~/.cache/anomalib` ; `TORCH_HOME` est dans le volume hf-cache.
    """
    root = os.environ.get("TORCH_HOME") or str(Path(tempfile.gettempdir()) / "torch")
    return Path(root) / "anomalib" / "pre_trained"


def auroc(scores, labels) -> float | None:
    """!Aire sous la courbe ROC (statistique de Mann-Whitney, rangs moyens pour les ex aequo).
    @param scores scores, plus haut = plus anormal.
    @param labels 1 (ou True) pour un défaut.
    @return AUROC, None s'il manque une des deux classes.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def datasets(category: str) -> tuple[list[Path], list[splits.Item]]:
    """!Images d'entraînement (train/good) et de val, vérifiées contre le holdout.
    @return (chemins train/good, éléments de val).
    @throws HoldoutLeakError une image du holdout dans l'un des deux ensembles.
    @throws ValueError ensemble vide, ou val sans image saine ou sans défaut.
    """
    train = splits.train_images(category)
    val = splits.items(category, "val")
    splits.assert_no_holdout(train, category)
    splits.assert_no_holdout([it.path for it in val], category)
    if not train:
        raise ValueError(f"{category} : aucune image sous train/good")
    if not any(not it.is_defect for it in val) or not any(it.is_defect for it in val):
        raise ValueError(f"{category} : val doit contenir des images saines et défectueuses")
    return train, val


def _download(dest: Path, archive: str) -> None:
    """!Télécharge une archive d'anomalib et l'extrait dans `dest` (archive supprimée après extraction).
    @param dest dossier d'extraction (créé).
    @param archive "imagenette" (jeu de pénalité) ou "teacher" (poids pré-entraînés du professeur).
    """
    from anomalib.data.utils import download_and_extract
    from anomalib.models.image.efficient_ad import lightning_model as lm

    info = {"imagenette": lm.IMAGENETTE_DOWNLOAD_INFO, "teacher": lm.WEIGHTS_DOWNLOAD_INFO}[archive]
    download_and_extract(dest, info)


def fetch_dir(target: Path, archive: str, problem) -> Path:
    """!Dossier extrait d'une archive, complet ou retéléchargé depuis zéro.

    L'extraction se fait dans `<target>.part`, renommé en `target` seulement s'il est complet : un
    téléchargement interrompu ne laisse jamais un `target` partiel. Un `target` incomplet (ancienne
    extraction interrompue, copie manuelle partielle) est supprimé puis retéléchargé.
    @param target dossier final.
    @param archive nom passé à `_download`.
    @param problem fonction (dossier) -> None si complet, sinon description du manque.
    @return `target`, complet.
    @throws RuntimeError archive téléchargée mais incomplète.
    """
    if target.is_dir():
        issue = problem(target)
        if issue is None:
            return target
        print(f"   {target} incomplet ({issue}) : nouveau téléchargement", flush=True)
        shutil.rmtree(target)
    part = target.with_name(target.name + ".part")
    if part.exists():
        shutil.rmtree(part)
    print(f"   téléchargement de {archive} sous {target}", flush=True)
    _download(part, archive)
    issue = problem(part)
    if issue is not None:
        shutil.rmtree(part, ignore_errors=True)
        raise RuntimeError(f"{archive} : archive incomplète après téléchargement ({issue})")
    os.replace(part, target)
    return target


def find_images(root: Path) -> list[Path]:
    """!Images (extensions `PENALTY_SUFFIXES`) sous `root`, récursivement, triées."""
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in PENALTY_SUFFIXES)


def penalty_images(root: Path) -> list[Path]:
    """!Images ImageNette sous `root`, téléchargées (environ 1,5 Go) si absentes ou incomplètes.
    @return chemins triés, au moins `IMAGENETTE_MIN_IMAGES`.
    @throws RuntimeError archive téléchargée mais incomplète.
    """
    def problem(d: Path) -> str | None:
        n = len(find_images(d))
        return None if n >= IMAGENETTE_MIN_IMAGES else f"{n} images, au moins {IMAGENETTE_MIN_IMAGES} attendues"

    return find_images(fetch_dir(root, "imagenette", problem))


def teacher_path(model_size: str = ead.MODEL_SIZE) -> Path:
    """!Fichier des poids pré-entraînés du professeur, téléchargé une fois sous `pretrained_dir()`.
    @param model_size "small" ou "medium".
    @return chemin du fichier `.pth` (non vide).
    @throws RuntimeError archive téléchargée mais sans ce fichier.
    """
    rel = Path("efficientad_pretrained_weights") / f"pretrained_teacher_{model_size}.pth"

    def problem(d: Path) -> str | None:
        f = d / rel
        return None if f.is_file() and f.stat().st_size > 0 else f"{rel} absent ou vide"

    return fetch_dir(pretrained_dir() / "efficientad", "teacher", problem) / rel


def load_teacher(model, model_size: str = ead.MODEL_SIZE) -> Path:
    """!Charge les poids pré-entraînés du professeur (`teacher_path`).
    @param model `EfficientAdModel`.
    @param model_size "small" ou "medium".
    @return chemin du fichier chargé.
    """
    import torch

    path = teacher_path(model_size)
    model.teacher.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return path


def load_images(paths, size: int) -> list:
    """!Lit des images (RGB) et les prépare comme à l'inférence (`efficientad.to_input`).
    @return tenseurs (1, 3, size, size) sur CPU.
    """
    from PIL import Image

    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(ead.to_input(np.asarray(im.convert("RGB")), size))
    return out


class PenaltyImages:
    """!Jeu de pénalité pour `torch.utils.data.DataLoader` (transformations d'anomalib).

    Redimensionnement au double de la taille, niveaux de gris avec probabilité 0,3, recadrage
    central, valeurs dans [0, 1].
    """

    def __init__(self, paths, size: int) -> None:
        import torch
        from torchvision.transforms import v2

        ## Chemins des images.
        self.paths = list(paths)
        ## Transformations appliquées à chaque image.
        self.transform = v2.Compose([v2.ToImage(), v2.Resize((2 * size, 2 * size), antialias=True),
                                     v2.RandomGrayscale(p=0.3), v2.CenterCrop((size, size)),
                                     v2.ToDtype(torch.float32, scale=True)])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        from PIL import Image

        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


def teacher_mean_std(model, images, device: str) -> dict:
    """!Moyenne et écart-type par canal des sorties du professeur sur les images d'entraînement.
    @return {"mean": (1, C, 1, 1), "std": (1, C, 1, 1)}.
    """
    import torch

    n, s, s2 = 0, None, None
    with torch.no_grad():
        for img in images:
            y = model.teacher(img.to(device)).double()
            n += y[:, 0].numel()
            s = y.sum(dim=(0, 2, 3)) if s is None else s + y.sum(dim=(0, 2, 3))
            s2 = (y ** 2).sum(dim=(0, 2, 3)) if s2 is None else s2 + (y ** 2).sum(dim=(0, 2, 3))
    mean = s / n
    std = torch.sqrt(torch.clamp(s2 / n - mean ** 2, min=0.0))
    return {"mean": mean.float()[None, :, None, None], "std": std.float()[None, :, None, None]}


def fit(model, images, penalty, steps: int, device: str) -> None:
    """!Entraîne élève et auto-encodeur (`steps` étapes, lot de 1 image saine + 1 de pénalité).
    @param images tenseurs train/good (1, 3, H, W) sur CPU.
    @param penalty `DataLoader` du jeu de pénalité, lot de 1.
    """
    import torch

    rng = random.Random(SEED)
    params = list(model.student.parameters()) + list(model.ae.parameters())
    optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, int(LR_DROP_AT * steps)),
                                                gamma=0.1)
    model.train()
    model.teacher.eval()
    order: list[int] = []
    penalty_iter = iter(penalty)
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(images)))
            rng.shuffle(order)
        batch = images[order.pop()].to(device)
        try:
            batch_imagenet = next(penalty_iter)
        except StopIteration:
            penalty_iter = iter(penalty)
            batch_imagenet = next(penalty_iter)
        loss_st, loss_ae, loss_stae = model(batch=batch, batch_imagenet=batch_imagenet.to(device))
        loss = loss_st + loss_ae + loss_stae
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % LOG_EVERY == 0 or step == steps:
            print(f"   étape {step}/{steps} : perte {loss.item():.4f} (st {loss_st.item():.4f}, "
                  f"ae {loss_ae.item():.4f}, stae {loss_stae.item():.4f})", flush=True)
    model.eval()


def map_quantiles(model, images, device: str) -> dict:
    """!Quantiles 90 % et 99,5 % des cartes élève/professeur et élève/auto-encodeur (non normalisées).
    @param images tenseurs d'images saines de val.
    @return {"qa_st", "qb_st", "qa_ae", "qb_ae"} (tenseurs scalaires sur `device`).
    """
    import torch
    from anomalib.models.image.efficient_ad.torch_model import reduce_tensor_elems

    maps_st, maps_ae = [], []
    with torch.no_grad():
        for img in images:
            st, ae = model.get_maps(img.to(device), normalize=False)
            maps_st.append(st)
            maps_ae.append(ae)
    out = {}
    for key, maps in (("st", maps_st), ("ae", maps_ae)):
        flat = reduce_tensor_elems(torch.cat(maps))
        out[f"qa_{key}"] = torch.quantile(flat, q=0.9).to(device)
        out[f"qb_{key}"] = torch.quantile(flat, q=0.995).to(device)
    return out


def load_mask(item: splits.Item, size: int) -> np.ndarray:
    """!Masque de vérité terrain (booléen size x size), vide pour une image saine."""
    if item.mask is None or not item.mask.is_file():
        return np.zeros((size, size), dtype=bool)
    from PIL import Image

    with Image.open(item.mask) as im:
        return np.asarray(im.convert("L").resize((size, size), Image.NEAREST)) > 0


def train(category: str, batch_size: int) -> Path:
    """!Entraîne EfficientAD-S pour une catégorie et écrit ses poids.
    @param category catégorie MVTec avec un découpage.
    @param batch_size ignoré : EfficientAD impose un lot de 1 (un message le signale).
    @return dossier des poids (`efficientad.pt`, `meta.json`).
    @throws HoldoutLeakError une image du holdout dans train ou val.
    """
    import torch

    if batch_size != TRAIN_BATCH_SIZE:
        print(f"   EfficientAD : taille de lot imposée à {TRAIN_BATCH_SIZE} (demandé {batch_size})",
              flush=True)
    steps = train_steps()
    size = ead.IMAGE_SIZE
    train_paths, val = datasets(category)
    out = weights.model_dir(MODEL, category)
    out.mkdir(parents=True, exist_ok=True)
    (out / weights.META).unlink(missing_ok=True)  # poids incomplets tant que meta.json n'est pas réécrit

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ead.build_model()
    load_teacher(model)
    model.to(device)

    images = load_images(train_paths, size)
    model.mean_std.update(teacher_mean_std(model, images, device))
    loader = torch.utils.data.DataLoader(PenaltyImages(penalty_images(imagenette_dir()), size),
                                         batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                                         generator=torch.Generator().manual_seed(SEED))
    print(f"   {len(images)} images saines, {len(loader.dataset)} images de pénalité, {steps} étapes, "
          f"{device}", flush=True)
    fit(model, images, loader, steps, device)
    del images, loader

    val_images = load_images([it.path for it in val], size)
    good = [img for img, it in zip(val_images, val, strict=True) if not it.is_defect]
    model.quantiles.update(map_quantiles(model, good, device))
    raw_scores, maps = [], []
    for img in val_images:
        raw, amap = ead.raw_outputs(model, img.to(device))
        raw_scores.append(raw)
        maps.append(amap)
    labels = [it.is_defect for it in val]
    norm = {"score_min": float(min(raw_scores)), "score_max": float(max(raw_scores)),
            "heatmap_min": ead.HEATMAP_FLOOR, "heatmap_max": float(max(raw_scores))}
    scores = [ead.normalize_score(r, norm) for r in raw_scores]
    threshold, f1 = calibration.best_f1_threshold(scores, labels)
    masks = np.stack([load_mask(it, size) for it in val])
    metrics = {"f1": f1, "auroc_image": auroc(scores, labels), "auroc_pixel": auroc(np.stack(maps), masks)}

    ckpt = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "norm": norm,
            "image_size": size, "model_size": ead.MODEL_SIZE, "teacher_out_channels": ead.TEACHER_OUT_CHANNELS}
    tmp = out / (ead.CHECKPOINT + ".part")
    torch.save(ckpt, tmp)
    os.replace(tmp, out / ead.CHECKPOINT)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    try:
        version = metadata.version("anomalib")
    except metadata.PackageNotFoundError:
        version = None
    weights.write_meta(MODEL, category, library="anomalib", library_version=version, threshold=threshold,
                       val_metrics=metrics,
                       extra={"train_steps": steps, "train_batch_size": TRAIN_BATCH_SIZE, "image_size": size,
                              "model_size": ead.MODEL_SIZE, "penalty_dataset": "imagenette2",
                              "train_images": len(train_paths), "val_images": len(val)})
    print(f"   val : F1 {f1:.3f}, AUROC image {metrics['auroc_image']}, AUROC pixel {metrics['auroc_pixel']}, "
          f"seuil {threshold:.3f}", flush=True)
    return out
