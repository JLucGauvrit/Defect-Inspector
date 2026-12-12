"""Socle des détecteurs réels : poids, découpage, calibration, classe de base, enregistrement, train.py."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from inspector import calibration, weights
from inspector.core import registry
from inspector.data import splits
from inspector.detectors import base

# Dossier backend/ (pour importer scripts/train.py).
BACKEND = Path(__file__).resolve().parents[1]


@pytest.fixture
def weights_root(tmp_path, monkeypatch):
    """Dossier de poids temporaire et vide, désigné par INSPECTOR_WEIGHTS_DIR."""
    root = tmp_path / "weights"
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(root))
    return root


@pytest.fixture
def mini_data(tmp_path, monkeypatch):
    """Catégorie « widget » : 2 images saines de train, val et holdout d'une image chacun par type."""
    data, split_dir = tmp_path / "data", tmp_path / "splits"
    cat = data / "mvtec" / "widget"
    for rel in ("train/good/000.png", "train/good/001.png", "test/good/000.png", "test/good/001.png",
                "test/crack/000.png", "test/crack/001.png",
                "ground_truth/crack/000_mask.png", "ground_truth/crack/001_mask.png"):
        (cat / rel).parent.mkdir(parents=True, exist_ok=True)
        (cat / rel).write_bytes(b"")
    split_dir.mkdir()
    (split_dir / "widget.json").write_text(json.dumps({
        "category": "widget",
        "val": {"good": ["test/good/000.png"], "crack": ["test/crack/000.png"]},
        "holdout": {"good": ["test/good/001.png"], "crack": ["test/crack/001.png"]}}))
    monkeypatch.setenv("INSPECTOR_DATA_DIR", str(data))
    monkeypatch.setenv("INSPECTOR_SPLITS_DIR", str(split_dir))
    return cat


# --- poids ---

def test_weights_dir_from_env(weights_root):
    """Les poids d'un modèle et d'une catégorie sont rangés sous INSPECTOR_WEIGHTS_DIR/<modèle>/<cat>."""
    assert weights.model_dir("patchcore", "screw") == weights_root / "patchcore" / "screw"


def test_missing_weights_message(weights_root):
    """Poids absents : WeightsMissingError (un LookupError) avec un message qui indique make train."""
    with pytest.raises(weights.WeightsMissingError) as e:
        weights.require("patchcore", "screw")
    assert str(e.value) == "Poids absents pour patchcore/screw : lance make train"
    assert isinstance(e.value, LookupError)


def test_write_and_read_meta(weights_root):
    """meta.json est relu tel qu'écrit ; sans lui le dossier ne compte pas ; un seuil hors [0, 1] est refusé."""
    (weights_root / "patchcore" / "screw").mkdir(parents=True)
    assert weights.categories_with_weights("patchcore") == []  # dossier sans meta.json : inachevé
    weights.write_meta("patchcore", "screw", library="anomalib", library_version="2.9.0", threshold=0.4,
                       val_metrics={"f1": 0.9, "auroc_pixel": None}, extra={"image_size": 256})
    meta = weights.read_meta("patchcore", "screw")
    assert meta["threshold"] == 0.4 and meta["val_metrics"] == {"f1": 0.9, "auroc_pixel": None}
    assert meta["library_version"] == "2.9.0" and meta["image_size"] == 256 and meta["trained_at"]
    assert weights.categories_with_weights("patchcore") == ["screw"]
    assert not list((weights_root / "patchcore" / "screw").glob("*.part"))
    with pytest.raises(ValueError, match="seuil"):
        weights.write_meta("patchcore", "screw", library="x", library_version=None, threshold=1.5, val_metrics={})


# --- découpage ---

def test_committed_splits_are_listed():
    """Les découpages commités (metal_nut, screw, carpet) sont listés."""
    assert {"metal_nut", "screw", "carpet"} <= set(splits.split_categories())


def test_items_and_masks(mini_data):
    """items donne chemin, défaut et masque de chaque image de val ; train_images liste les images saines."""
    val = splits.items("widget", "val")
    assert [(i.path.name, i.defect, i.is_defect) for i in val] == [("000.png", "crack", True),
                                                                    ("000.png", "good", False)]
    assert val[0].mask == mini_data / "ground_truth" / "crack" / "000_mask.png" and val[1].mask is None
    assert [p.name for p in splits.train_images("widget")] == ["000.png", "001.png"]


def test_unknown_category(mini_data):
    """Catégorie sans découpage : SplitMissingError avec un message qui indique make data."""
    with pytest.raises(splits.SplitMissingError, match="make data"):
        splits.load_split("absent")


def test_holdout_guard(mini_data):
    """assert_no_holdout accepte train et val, et refuse un ensemble qui contient une image du holdout."""
    ok = splits.train_images("widget") + [i.path for i in splits.items("widget", "val")]
    splits.assert_no_holdout(ok, "widget")
    with pytest.raises(splits.HoldoutLeakError, match="1 image"):
        splits.assert_no_holdout(ok + [mini_data / "test" / "crack" / "001.png"], "widget")


def test_committed_splits_are_disjoint():
    """Dans chaque découpage commité, val et holdout sont non vides et sans image commune."""
    for cat in ("metal_nut", "screw", "carpet"):
        s = splits.load_split(cat)
        val = {p for ps in s["val"].values() for p in ps}
        holdout = {p for ps in s["holdout"].values() for p in ps}
        assert val and holdout and not val & holdout


# --- calibration ---

def test_best_f1_threshold():
    """Le seuil retenu est celui qui maximise le F1 sur val."""
    t, f1 = calibration.best_f1_threshold([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert t == 0.8 and f1 == 1.0
    t, f1 = calibration.best_f1_threshold([0.1, 0.6, 0.5, 0.9], [0, 0, 1, 1])
    assert t == 0.5 and f1 == pytest.approx(0.8)


def test_best_f1_threshold_needs_defects():
    """Sans aucune image défectueuse, la calibration lève ValueError."""
    with pytest.raises(ValueError):
        calibration.best_f1_threshold([0.1, 0.2], [0, 0])


# --- classe de base ---

class Toy(base.CategoryDetector):
    """Détecteur minimal : note les catégories chargées et renvoie une sortie fixe hors bornes."""

    name, family = "toy", "Test"

    def __init__(self):
        """Crée le détecteur, sans catégorie chargée."""
        super().__init__()
        self.loaded = []

    def _load_category(self, category, path):
        """Note la catégorie chargée."""
        self.loaded.append(category)
        return {"path": path}

    def _infer(self, state, image, category):
        """Score 1,7 (à borner), heatmap 4x4 (à redimensionner) et une boîte."""
        return 1.7, np.full((4, 4), 0.5), [(1, 2, 3, 4, 0.9)]


def test_base_detector(mini_data, weights_root):
    """CategoryDetector exige load(), charge les poids une fois, borne le score, redimensionne la heatmap."""
    weights.write_meta("toy", "widget", library="test", library_version=None, threshold=0.6,
                       val_metrics={})
    det = Toy()
    with pytest.raises(RuntimeError, match="load"):
        det.predict(np.zeros((10, 20, 3), np.uint8), "widget")
    det.load()
    res = det.predict(np.zeros((10, 20, 3), np.uint8), "widget")
    det.predict(np.zeros((10, 20, 3), np.uint8), "widget")
    assert det.loaded == ["widget"]                      # poids chargés une seule fois
    assert res.score == 1.0 and res.is_defect            # score borné à [0, 1], seuil de meta.json
    assert res.heatmap.shape == (10, 20) and res.heatmap.dtype == np.float32
    assert res.boxes == [(1.0, 2.0, 3.0, 4.0, 0.9)] and res.model_name == "toy" and res.latency_ms >= 0
    det.unload()
    assert det._models == {}


def test_base_detector_missing_weights(mini_data, weights_root):
    """Prédiction sans poids pour la catégorie : WeightsMissingError."""
    det = Toy()
    det.load()
    with pytest.raises(weights.WeightsMissingError, match="toy/widget"):
        det.predict(np.zeros((4, 4, 3), np.uint8), "widget")


def test_resize_heatmap_clips():
    """resize_heatmap borne à [0, 1] et accepte les formes (1, 1, H, W) et (H, W, 1)."""
    h = base.resize_heatmap(np.array([[-1.0, 2.0]]), (3, 4))
    assert h.shape == (3, 4) and h.min() >= 0 and h.max() <= 1
    assert base.resize_heatmap(np.ones((1, 1, 5, 6)), (5, 6)).shape == (5, 6)
    assert base.resize_heatmap(np.ones((5, 6, 1)), (10, 12)).shape == (10, 12)


# --- enregistrement ---

def test_registration_needs_weights(weights_root, monkeypatch):
    """Seuls sont enregistrés les détecteurs dont le module existe et qui ont des poids (sauf Clipstral)."""
    import inspector.detectors as det

    monkeypatch.setattr(registry, "_FACTORIES", {})
    monkeypatch.setattr(det, "SPECS", [("patchcore", "inspector.detectors.base", "CategoryDetector"),
                                       ("clipstral", "inspector.detectors.base", "CategoryDetector"),
                                       ("yolo11n", "inspector.detectors.absent", "X")])
    weights.write_meta("yolo11n", "screw", library="t", library_version=None, threshold=0.5, val_metrics={})
    # patchcore sans poids : ignoré ; clipstral sans poids : enregistré ; module yolo absent : ignoré
    assert det.register_available() == ["clipstral"]


# --- train.py ---

def test_train_cli(mini_data, monkeypatch, tmp_path):
    """train.py lit les catégories (virgules ou espaces), refuse une catégorie inconnue, appelle train()."""
    monkeypatch.syspath_prepend(str(BACKEND / "scripts"))
    train = importlib.import_module("train")
    assert train.parse_categories(["a,b", "b", "c"]) == ["a", "b", "c"]
    with pytest.raises(SystemExit):
        train.main(["--model", "patchcore", "--categories", "absent"])

    calls = []
    fake = type(sys)("train_patchcore")
    fake.train = lambda category, batch_size: calls.append((category, batch_size)) or tmp_path
    monkeypatch.setitem(sys.modules, "train_patchcore", fake)
    assert train.main(["--model", "patchcore", "--categories", "widget", "--batch-size", "2"]) == 0
    assert calls == [("widget", 2)]
