"""Détecteur YOLO11n : masque -> boîtes, jeu YOLO sans holdout, entraînement et inférence avec un faux Ultralytics."""
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inspector import weights
from inspector.data import splits
from inspector.detectors import yolo

## Dossier backend/ (pour importer scripts/train_yolo.py).
BACKEND = Path(__file__).resolve().parents[1]

## Types de défaut de la catégorie factice : nombre d'images en val, puis en holdout.
VAL = {"crack": 5, "hole": 3, "good": 2}
HOLDOUT = {"crack": 1, "hole": 1, "good": 1}


@pytest.fixture
def train_yolo(monkeypatch):
    """Module scripts/train_yolo.py, importé depuis le dossier des scripts."""
    monkeypatch.syspath_prepend(str(BACKEND / "scripts"))
    return importlib.import_module("train_yolo")


@pytest.fixture
def widget(tmp_path, monkeypatch):
    """Catégorie « widget » : images 32x32 de valeur de gris unique, masques carrés de 10x10.

    @return {valeur de gris: (sous-ensemble, chemin relatif)}.
    """
    data, split_dir = tmp_path / "data", tmp_path / "splits"
    cat = data / "mvtec" / "widget"
    split, values, v = {"val": {}, "holdout": {}}, {}, 10
    for subset, counts, offset in (("val", VAL, 0), ("holdout", HOLDOUT, 100)):
        for defect, n in counts.items():
            for i in range(offset, offset + n):
                rel = f"test/{defect}/{i:03d}.png"
                (cat / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((32, 32, 3), v, np.uint8)).save(cat / rel)
                if defect != "good":
                    mask = np.zeros((32, 32), np.uint8)
                    mask[5:15, 8:18] = 255
                    m = cat / "ground_truth" / defect / f"{i:03d}_mask.png"
                    m.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(mask).save(m)
                split[subset].setdefault(defect, []).append(rel)
                values[v] = (subset, rel)
                v += 5
    split_dir.mkdir()
    (split_dir / "widget.json").write_text(json.dumps({"category": "widget", **split}))
    monkeypatch.setenv("INSPECTOR_DATA_DIR", str(data))
    monkeypatch.setenv("INSPECTOR_SPLITS_DIR", str(split_dir))
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path / "weights"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    return values


# faux Ultralytics

class FakeYOLO:
    """Score = valeur moyenne de l'image / 255 ; deux boîtes (confiances score et score / 2)."""

    seen: list[tuple[tuple, float, dict]] = []   # (forme, moyenne, réglages) de chaque predict
    trained: list[dict] = []

    def __init__(self, path, task=None):
        """Garde le chemin des poids (jamais lu)."""
        self.path = path

    def predict(self, image, **kw):
        """Note l'appel ; aucune boîte pour une image noire, sinon deux boîtes."""
        FakeYOLO.seen.append((image.shape, float(image.mean()), kw))
        FakeYOLO.last = (image, kw)
        s = float(image.mean()) / 255
        if s == 0:
            xyxy, conf = np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
        else:
            xyxy = np.array([[1, 2, 10, 12], [3, 4, 5, 6]], np.float32)
            conf = np.array([s, s / 2], np.float32)
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=xyxy, conf=conf))]

    def train(self, **kw):
        """Note les réglages, écrit un faux best.pt et des métriques (mAP50 seule)."""
        FakeYOLO.trained.append(kw)
        best = Path(kw["project"]) / kw["name"] / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"poids")
        self.trainer = SimpleNamespace(best=str(best), metrics={"metrics/mAP50(B)": 0.5})


@pytest.fixture
def fake_ultralytics(monkeypatch):
    """Module `ultralytics` factice (classe `FakeYOLO`, réglages modifiables), historique remis à zéro."""
    mod = types.ModuleType("ultralytics")
    mod.YOLO, mod.__version__ = FakeYOLO, "0.0-test"
    mod.settings = {"sync": False}
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    FakeYOLO.seen, FakeYOLO.trained = [], []
    return mod


# import léger

def test_import_does_not_load_ultralytics():
    """Importer le détecteur et le script d'entraînement ne charge ni ultralytics ni torch."""
    code = ("import sys, inspector.detectors.yolo, train_yolo; "
            "heavy = [m for m in ('ultralytics', 'torch') if m in sys.modules]; "
            "assert not heavy, heavy")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(BACKEND / "src"), str(BACKEND / "scripts")])}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# masque -> boîtes

def test_mask_to_boxes_two_components_tiny_filtered():
    """Une boîte par composante connexe ; les trop petites sont écartées (sauf min_area=1)."""
    mask = np.zeros((60, 80), np.uint8)
    mask[10:20, 5:25] = 255        # 200 px
    mask[30:50, 40:52] = 1         # 240 px
    mask[55:57, 70:72] = 255       # 4 px : filtrée
    assert yolo.mask_to_boxes(mask) == [(5, 10, 25, 20), (40, 30, 52, 50)]
    assert len(yolo.mask_to_boxes(mask, min_area=1)) == 3
    assert yolo.mask_to_boxes(np.zeros((8, 8))) == []


def test_mask_to_boxes_shapes_and_diagonals():
    """8-connexité (diagonale, formes en L et en U), masque RVB accepté, masque 1D refusé."""
    mask = np.zeros((20, 20), bool)
    for i in range(10):            # diagonale : une seule composante en 8-connexité
        mask[i, i] = True
    mask[12:20, 2:4] = True        # forme en L
    mask[18:20, 2:10] = True
    assert yolo.mask_to_boxes(mask, min_area=1) == [(0, 0, 10, 10), (2, 12, 10, 20)]
    rgb = np.repeat(mask[..., None], 3, axis=2).astype(np.uint8) * 255
    assert yolo.mask_to_boxes(rgb, min_area=1) == yolo.mask_to_boxes(mask, min_area=1)
    u = np.zeros((10, 10), bool)   # forme en U : les deux branches se rejoignent plus bas
    u[0:9, 1] = u[0:9, 8] = u[8, 1:9] = True
    assert yolo.mask_to_boxes(u, min_area=1) == [(1, 0, 9, 9)]
    with pytest.raises(ValueError):
        yolo.mask_to_boxes(np.zeros(5))


def test_mask_to_boxes_order_and_keep_largest():
    """Boîtes triées par (y1, x1) ; keep_largest garde la plus grande composante même trop petite."""
    mask = np.zeros((30, 30), bool)
    mask[20:22, 0:2] = True        # 4 px, plus bas mais plus à gauche
    mask[0:3, 20:23] = True        # 9 px, en haut à droite
    assert yolo.mask_to_boxes(mask, min_area=1) == [(20, 0, 23, 3), (0, 20, 2, 22)]  # tri par (y1, x1)
    assert yolo.mask_to_boxes(mask) == []
    assert yolo.mask_to_boxes(mask, keep_largest=True) == [(20, 0, 23, 3)]
    assert yolo.mask_to_boxes(np.zeros((5, 5)), keep_largest=True) == []


def test_yolo_label_lines():
    """Ligne d'étiquette YOLO : classe puis centre et taille normalisés par la taille de l'image."""
    assert yolo.yolo_label_lines([(0, 0, 50, 20)], 2, 100, 40) == ["2 0.250000 0.250000 0.500000 0.500000"]


# jeu YOLO

def test_dataset_has_no_holdout_image(widget, train_yolo):
    """Le jeu YOLO n'utilise que les images défectueuses de val, sans holdout, et se reconstruit à l'identique."""
    ds = train_yolo.build_dataset("widget")
    assert ds.root == splits.data_dir() / "yolo" / "widget" and ds.classes == ["crack", "hole"]
    assert [it.defect for it in ds.val] == ["crack", "hole"]        # 20 % par type, au moins un
    assert len(ds.train) == 6 and not {it.path for it in ds.train} & {it.path for it in ds.val}

    written = sorted((ds.root / "images").rglob("*.png"))
    assert len(written) == 8
    values = {int(np.asarray(Image.open(p))[0, 0, 0]) for p in written}
    assert len(values) == 8 and all(widget[v][0] == "val" and "good" not in widget[v][1] for v in values)
    sources = json.loads((ds.root / "sources.json").read_text())
    holdout = splits.holdout_paths("widget")
    assert len(sources) == 8 and not {Path(p).resolve() for p in sources.values()} & holdout

    label = (ds.root / "labels" / "train" / f"{ds.train[0].defect}_{ds.train[0].path.stem}.txt").read_text()
    assert label.split()[1:] == ["0.406250", "0.312500", "0.312500", "0.312500"]
    data = json.loads(ds.yaml.read_text())
    assert data["names"] == ["crack", "hole"] and data["val"] == "images/val"

    again = train_yolo.build_dataset("widget")                       # graine fixe, dossier refait
    assert [it.path for it in again.val] == [it.path for it in ds.val]
    assert len(list((ds.root / "images").rglob("*.png"))) == 8


def test_dataset_refuses_holdout_leak(widget, train_yolo):
    """Un découpage corrompu qui met une image du holdout dans val est refusé."""
    p = splits.splits_dir() / "widget.json"
    split = json.loads(p.read_text())
    split["val"]["crack"].append(split["holdout"]["crack"][0])       # découpage corrompu
    p.write_text(json.dumps(split))
    with pytest.raises(splits.HoldoutLeakError):
        train_yolo.build_dataset("widget")


def test_dataset_keeps_largest_tiny_component(widget, train_yolo, caplog):
    """Un masque dont toutes les composantes sont trop petites garde la plus grande, avec un avertissement."""
    mask = np.zeros((32, 32), np.uint8)
    mask[2:4, 2:4] = 255                                             # 4 px < MIN_COMPONENT_AREA
    for p in (splits.category_root("widget") / "ground_truth").rglob("*_mask.png"):
        Image.fromarray(mask).save(p)
    with caplog.at_level("WARNING", logger="inspector"):
        ds = train_yolo.build_dataset("widget")
    labels = sorted((ds.root / "labels").rglob("*.txt"))
    assert len(labels) == 8 and all(p.read_text().split()[1:] == ["0.093750", "0.093750", "0.062500", "0.062500"]
                                    for p in labels)
    assert "plus grande composante gardée" in caplog.text and "000.png" in caplog.text


def test_auroc(train_yolo):
    """AUROC : cas intermédiaire, ex aequo, et None avec une seule classe."""
    assert train_yolo.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert train_yolo.auroc([0.5, 0.5], [0, 1]) == 0.5
    assert train_yolo.auroc([0.5], [1]) is None


# entraînement et inférence avec un faux Ultralytics

def test_train_with_fake_ultralytics(widget, train_yolo, fake_ultralytics, tmp_path):
    """Entraînement : sorties Ultralytics hors du dossier courant, calibration sans holdout, meta.json complet."""
    out = train_yolo.train("widget", batch_size=2)
    assert out == weights.model_dir("yolo11n", "widget") and (out / "best.pt").read_bytes() == b"poids"
    assert not list(out.glob("*.part"))

    kw = FakeYOLO.trained[0]
    assert kw["batch"] == 2 and kw["data"].startswith(str(splits.data_dir()))
    project = Path(kw["project"])                                    # sorties d'Ultralytics hors du cwd
    assert project.is_absolute() and not project.is_relative_to(Path.cwd()) and not project.exists()
    assert fake_ultralytics.settings["runs_dir"] == str(project)
    assert fake_ultralytics.settings["weights_dir"] == str(tmp_path / "torch" / "ultralytics")

    # calibration : 2 images de YOLO-val et 2 saines de val, aucune du holdout ni de YOLO-train
    images = [mean for shape, mean, _ in FakeYOLO.seen if shape[:2] == (32, 32)]
    assert [shape for shape, _, _ in FakeYOLO.seen if shape[:2] != (32, 32)] == [(640, 640, 3)]  # préchauffage
    seen = {int(round(v)) for v in images}
    assert len(images) == 4 and all(widget[v][0] == "val" for v in seen)
    assert sum("good" in widget[v][1] for v in seen) == 2

    meta = weights.read_meta("yolo11n", "widget")
    assert 0 <= meta["threshold"] <= 1 and meta["library"] == "ultralytics"
    assert meta["library_version"] == "0.0-test" and meta["classes"] == ["crack", "hole"]
    assert meta["calibration_set"]["defect"] == 2 and meta["calibration_set"]["good"] == 2
    assert meta["calibration_set"]["biased"] is True
    assert meta["val_metrics"]["map50"] == 0.5 and meta["val_metrics"]["map50_95"] is None
    assert meta["val_metrics"]["f1"] is not None and meta["image_size"] == 640
    assert set(meta["val_metrics"]) == {"f1", "auroc_image", "map50", "map50_95"}


def test_predict_with_fake_ultralytics(widget, fake_ultralytics):
    """Image envoyée en BGR à la taille de meta.json ; score = meilleure confiance ; boîtes sous le seuil écartées."""
    d = weights.model_dir("yolo11n", "widget")
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"poids")
    weights.write_meta("yolo11n", "widget", library="ultralytics", library_version=None, threshold=0.3,
                       val_metrics={}, extra={"image_size": 320})
    det = yolo.YoloDetector()
    det.load()
    image = np.zeros((16, 24, 3), np.uint8)
    image[..., 0] = 255                                              # rouge pur : moyenne 85
    res = det.predict(image, "widget")
    sent, kw = FakeYOLO.last
    assert sent[0, 0].tolist() == [0, 0, 255] and kw["imgsz"] == 320  # BGR pour Ultralytics
    assert res.score == pytest.approx(1 / 3) and res.is_defect and res.heatmap is None
    assert res.boxes == [(1.0, 2.0, 10.0, 12.0, pytest.approx(1 / 3))]  # 1/6 < seuil : boîte écartée
    empty = det.predict(np.zeros((16, 24, 3), np.uint8), "widget")
    assert empty.score == 0.0 and not empty.is_defect and empty.boxes == []
    det.unload()
    assert det._models == {}


def test_warmup_happens_at_load_not_in_timed_infer(widget, fake_ultralytics, monkeypatch):
    """Le préchauffage a lieu au chargement des poids, une seule fois, hors de la latence mesurée."""
    d = weights.model_dir("yolo11n", "widget")
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"poids")
    weights.write_meta("yolo11n", "widget", library="ultralytics", library_version=None, threshold=0.3,
                       val_metrics={}, extra={"image_size": 320})
    det = yolo.YoloDetector()
    det.load()
    det.prepare("widget")                                            # _load_category seul, sans _infer
    assert len(FakeYOLO.seen) == 1
    shape, mean, warm_kw = FakeYOLO.seen[0]
    assert shape == (320, 320, 3) and mean == 0.0

    infers = []
    real_infer = det._infer
    monkeypatch.setattr(det, "_infer", lambda *a: infers.append(len(FakeYOLO.seen)) or real_infer(*a))
    det.predict(np.full((16, 24, 3), 9, np.uint8), "widget")
    assert infers == [1] and len(FakeYOLO.seen) == 2                # pas de second préchauffage
    assert FakeYOLO.seen[1][2] == warm_kw                            # mêmes imgsz, device, conf


# vrai Ultralytics (image dev), sans téléchargement

def test_telemetry_disabled_after_load(tmp_path):
    """Après load(), la télémétrie d'Ultralytics est coupée et ce réglage est écrit sous YOLO_CONFIG_DIR."""
    if importlib.util.find_spec("ultralytics") is None:             # sans l'importer ici (mémoire)
        pytest.skip("ultralytics absent")
    code = ("from inspector.detectors import yolo; d = yolo.YoloDetector(); d.load(); "
            "from ultralytics.utils import SETTINGS; from ultralytics.utils.events import events; "
            "assert events.enabled is False and SETTINGS['sync'] is False, (events.enabled, SETTINGS['sync'])")
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env.update(YOLO_CONFIG_DIR=str(tmp_path / "cfg"), PYTHONPATH=str(BACKEND / "src"))
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    settings = next((tmp_path / "cfg").rglob("settings.json"))     # réglages neufs, écrits sous YOLO_CONFIG_DIR
    assert json.loads(settings.read_text())["sync"] is False

def test_real_ultralytics_smoke(widget, tmp_path):
    """Vrai Ultralytics, poids aléatoires : prédiction de bout en bout sans téléchargement."""
    ul = pytest.importorskip("ultralytics")
    model = ul.YOLO("yolo11n.yaml")                                  # architecture seule, poids aléatoires
    d = weights.model_dir("yolo11n", "widget")
    d.mkdir(parents=True)
    model.save(str(d / "best.pt"))
    weights.write_meta("yolo11n", "widget", library="ultralytics", library_version=ul.__version__,
                       threshold=0.5, val_metrics={}, extra={"image_size": 64})
    det = yolo.YoloDetector()
    det.load()
    res = det.predict(np.random.default_rng(0).integers(0, 255, (48, 80, 3), np.uint8), "widget")
    assert 0.0 <= res.score <= 1.0 and res.heatmap is None
    assert all(len(b) == 5 for b in res.boxes)
    det.unload()
