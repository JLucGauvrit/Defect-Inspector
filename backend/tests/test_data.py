"""Préparation de MVTec AD sur un petit samples.json factice (aucun téléchargement)."""
import json
import random

import numpy as np
import pytest
from PIL import Image

from inspector.data import mvtec

# Nombre d'images de test par type de défaut dans le samples.json factice, pour chaque catégorie.
N_TEST = {"good": 7, "bent": 6, "color": 5, "flip": 1}


def _sample(i, category, split, defect, mask=None):
    """Entrée de samples.json au format FiftyOne (nom de fichier suffixé « -<i> », masque facultatif)."""
    s = {"_id": {"$oid": f"{i:024x}"}, "filepath": f"data/data_{i % 3}/{i:03d}-{i}.png",
         "_media_type": "image", "category": {"_cls": "Classification", "label": category},
         "defect": {"_cls": "Classification", "label": defect}, "split": split}
    if mask:
        s["defect_mask"] = {"_cls": "Segmentation", "mask_path": mask}
    return s


@pytest.fixture
def raw():
    """Format FiftyOne : noms dédoublonnés « <nom>-<n> », masques à part dans fields/."""
    out, i = [], 0
    for category in ("metal_nut", "screw"):
        for _ in range(4):
            out.append(_sample(i, category, "train", "good"))
            i += 1
        for defect, n in N_TEST.items():
            for _ in range(n):
                mask = None if defect == "good" else f"fields/defect_mask/defect_mask_0/{i:03d}_mask-{i}.png"
                out.append(_sample(i, category, "test", defect, mask))
                i += 1
    random.Random(1).shuffle(out)
    return {"samples": out}


def test_parse_fields(raw):
    """parse_samples lit tous les champs, retire le suffixe FiftyOne et calcule les chemins MVTec."""
    samples = mvtec.parse_samples(raw)
    assert len(samples) == len(raw["samples"])
    s = next(s for s in samples if s.defect == "bent")
    assert s.category in {"metal_nut", "screw"} and s.split == "test"
    assert s.filepath.startswith("data/") and s.mask_path.startswith("fields/defect_mask/")
    assert "-" not in s.name                                  # suffixe FiftyOne retiré
    assert s.rel_path == f"test/bent/{s.name}.png"
    assert s.mask_rel_path == f"ground_truth/bent/{s.name}_mask.png"
    good = [s for s in samples if s.defect == "good"]
    assert all(s.mask_path is None and s.mask_rel_path is None for s in good)
    assert {s.split for s in good} == {"train", "test"}
    assert all(s.rel_path.startswith("train/good/") for s in samples if s.split == "train")


def test_parse_filters_categories(raw):
    """Seules les catégories demandées sont gardées."""
    samples = mvtec.parse_samples(raw, ["screw"])
    assert {s.category for s in samples} == {"screw"}
    assert len(samples) == 4 + sum(N_TEST.values())


def test_parse_unknown_category(raw):
    """Une catégorie demandée mais absente de l'export lève ValueError en la nommant."""
    with pytest.raises(ValueError, match="carpet"):
        mvtec.parse_samples(raw, ["screw", "carpet"])


def test_parse_rejects_defective_train(raw):
    """Une image défectueuse dans l'ensemble d'entraînement est refusée."""
    raw["samples"].append(_sample(999, "screw", "train", "bent", "fields/m.png"))
    with pytest.raises(ValueError, match="entraînement"):
        mvtec.parse_samples(raw)


def test_parse_rejects_defect_without_mask(raw):
    """Une image défectueuse sans masque est refusée."""
    raw["samples"].append(_sample(999, "screw", "test", "bent"))
    with pytest.raises(ValueError, match="masque"):
        mvtec.parse_samples(raw)


def test_name_collision_keeps_fiftyone_names():
    """Si deux fichiers ont le même nom d'origine, les noms FiftyOne sont gardés pour rester distincts."""
    raw = {"samples": [_sample(1, "screw", "test", "good"), _sample(2, "screw", "test", "good")]}
    raw["samples"][1]["filepath"] = "data/data_9/001-7.png"   # 001-1 et 001-7 : même nom d'origine
    names = {s.name for s in mvtec.parse_samples(raw)}
    assert names == {"001-1", "001-7"}


def test_split_reproducible_and_order_independent(raw):
    """Le découpage ne dépend que de la graine, pas de l'ordre des échantillons, et se sérialise en JSON."""
    a = mvtec.make_split(mvtec.parse_samples(raw), "metal_nut")
    random.Random(2).shuffle(raw["samples"])
    b = mvtec.make_split(mvtec.parse_samples(raw), "metal_nut")
    assert a == b
    assert json.loads(json.dumps(a)) == a                     # sérialisable tel quel
    assert mvtec.make_split(mvtec.parse_samples(raw), "metal_nut", seed=1) != a


def test_split_stratified_and_complete(raw):
    """Chaque type de défaut est coupé en deux moitiés val / holdout qui couvrent tout le test."""
    samples = mvtec.parse_samples(raw)
    split = mvtec.make_split(samples, "metal_nut")
    assert split["seed"] == mvtec.SEED and split["category"] == "metal_nut"
    for defect, n in N_TEST.items():
        assert len(split["val"][defect]) == n // 2
        assert len(split["holdout"][defect]) == n - n // 2
        assert all(p.startswith(f"test/{defect}/") for p in split["val"][defect] + split["holdout"][defect])
    mvtec.check_split(split, samples)                         # couvre tout le test, sans recouvrement


def test_check_split_detects_stale(raw):
    """check_split détecte une image à la fois en val et en holdout, et un découpage périmé."""
    samples = mvtec.parse_samples(raw)
    split = mvtec.make_split(samples, "screw")
    split["val"]["bent"].append(split["holdout"]["bent"][0])
    with pytest.raises(ValueError, match="à la fois"):
        mvtec.check_split(split, samples)
    split = mvtec.make_split(samples, "screw")
    split["holdout"]["bent"].pop()
    with pytest.raises(ValueError, match="ne correspond plus"):
        mvtec.check_split(split, samples)


def test_load_or_create_split(raw, tmp_path):
    """Le découpage est écrit au premier appel, relu ensuite, et refait seulement avec resplit."""
    samples = mvtec.parse_samples(raw)
    path = tmp_path / "splits" / "screw.json"
    first = mvtec.load_or_create_split(path, samples, "screw")
    assert json.loads(path.read_text(encoding="utf-8")) == first
    # Un découpage enregistré est relu tel quel, même avec une autre graine.
    assert mvtec.load_or_create_split(path, samples, "screw", seed=5) == first
    assert mvtec.load_or_create_split(path, samples, "screw", seed=5, resplit=True)["seed"] == 5


def test_install_mvtec_layout(raw, tmp_path):
    """install recrée l'arborescence MVTec, convertit les masques en 0/255 et ne refait rien au second appel."""
    samples = mvtec.parse_samples(raw, ["screw"])
    raw_dir, root = tmp_path / "raw", tmp_path / "mvtec"
    for s in samples:                                         # fichiers « téléchargés »
        (raw_dir / s.filepath).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (40, 40, 40)).save(raw_dir / s.filepath)
        if s.mask_path:
            (raw_dir / s.mask_path).parent.mkdir(parents=True, exist_ok=True)
            m = np.zeros((8, 8), np.uint8)
            m[2:4, 2:4] = 1                                   # masque 0/1 : doit sortir en 0/255
            Image.fromarray(m).save(raw_dir / s.mask_path)

    assert mvtec.missing(samples, root) == samples
    mvtec.install(samples, raw_dir, root)
    assert mvtec.missing(samples, root) == []                 # idempotent : plus rien à faire

    cat = root / "screw"
    assert len(list((cat / "train" / "good").glob("*.png"))) == 4
    assert len(list((cat / "test" / "bent").glob("*.png"))) == N_TEST["bent"]
    assert len(list((cat / "ground_truth" / "bent").glob("*_mask.png"))) == N_TEST["bent"]
    assert not (cat / "ground_truth" / "good").exists()
    s = next(s for s in samples if s.defect == "color")
    mask = np.asarray(Image.open(cat / s.mask_rel_path))
    assert mask.dtype == np.uint8 and set(np.unique(mask)) == {0, 255}
    assert not list(raw_dir.rglob("*.png"))                   # fichiers bruts déplacés


def test_examples(raw, tmp_path):
    """Les exemples viennent du holdout (deux sains, un par défaut) et remplacent les anciens fichiers."""
    samples = mvtec.parse_samples(raw, ["screw"])
    split = mvtec.make_split(samples, "screw")
    picked = mvtec.pick_examples(split)
    assert len(picked) == 5
    assert [p.split("/")[1] for p in picked] == ["good", "good", "bent", "color", "flip"]
    holdout = {p for paths in split["holdout"].values() for p in paths}
    assert set(picked) <= holdout

    cat_root = tmp_path / "mvtec" / "screw"
    for p in picked:
        (cat_root / p).parent.mkdir(parents=True, exist_ok=True)
        (cat_root / p).write_bytes(b"png")
    dest = tmp_path / "examples" / "screw"
    dest.mkdir(parents=True)
    (dest / "stale_000.png").write_bytes(b"old")
    files = mvtec.copy_examples(picked, cat_root, dest)
    assert sorted(dest.glob("*.png")) == files and len(files) == 5
    assert files[0].name.startswith("bent_")


def test_summary(raw):
    """Le résumé affiche une ligne par type de défaut (train, val, holdout, total) et une ligne total."""
    samples = mvtec.parse_samples(raw)
    text = mvtec.summary(samples, mvtec.make_split(samples, "screw"))
    lines = text.splitlines()
    assert lines[0] == "screw"
    assert lines[2].split() == ["good", "4", "3", "4", "11"]
    assert lines[-1].split() == ["total", "4", "8", "11", "23"]
