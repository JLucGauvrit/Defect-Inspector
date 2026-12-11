"""EfficientAD : import léger, normalisation, données d'entraînement, entraînement court et rechargement."""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from inspector import weights
from inspector.data import splits
from inspector.detectors import efficientad as ead

BACKEND = Path(__file__).resolve().parents[1]


def _trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(BACKEND / "scripts"))
    return importlib.import_module("train_efficientad")


def _png(path: Path, rng, size=32, mask=False) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    if mask:
        a = np.zeros((size, size), np.uint8)
        a[8:16, 8:16] = 255
        Image.fromarray(a).save(path)
    else:
        Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)).save(path)


@pytest.fixture
def mini_data(tmp_path, monkeypatch):
    """Catégorie « widget » en vraies images : 3 saines de train, val et holdout avec sains et défauts."""
    rng = np.random.default_rng(0)
    data, split_dir = tmp_path / "data", tmp_path / "splits"
    cat = data / "mvtec" / "widget"
    for rel in ("train/good/000.png", "train/good/001.png", "train/good/002.png", "test/good/000.png",
                "test/good/001.png", "test/good/002.png", "test/crack/000.png", "test/crack/001.png"):
        _png(cat / rel, rng)
    for rel in ("ground_truth/crack/000_mask.png", "ground_truth/crack/001_mask.png"):
        _png(cat / rel, rng, mask=True)
    split_dir.mkdir()
    (split_dir / "widget.json").write_text(json.dumps({
        "category": "widget",
        "val": {"good": ["test/good/000.png", "test/good/002.png"], "crack": ["test/crack/000.png"]},
        "holdout": {"good": ["test/good/001.png"], "crack": ["test/crack/001.png"]}}))
    monkeypatch.setenv("INSPECTOR_DATA_DIR", str(data))
    monkeypatch.setenv("INSPECTOR_SPLITS_DIR", str(split_dir))
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path / "weights"))
    return cat


def test_import_does_not_load_ml_libs():
    code = ("import sys; sys.path.insert(0, 'scripts'); "
            "import inspector.detectors.efficientad as m, train_efficientad; "
            "heavy = [x for x in ('torch', 'torchvision', 'anomalib', 'lightning') if x in sys.modules]; "
            "assert not heavy, heavy; "
            "d = m.EfficientAdDetector; "
            "assert (d.name, d.family, d.needs_defect_images) == ('efficientad', 'Prof-élève', False)")
    env = {**os.environ, "PYTHONPATH": str(BACKEND / "src")}
    subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env=env, check=True)


def test_scale_and_normalization():
    norm = {"score_min": 0.2, "score_max": 1.2, "heatmap_min": 0.0, "heatmap_max": 2.0}
    assert ead.normalize_score(0.2, norm) == 0.0 and ead.normalize_score(1.2, norm) == 1.0
    assert ead.normalize_score(0.7, norm) == pytest.approx(0.5)
    assert ead.normalize_score(-5.0, norm) == 0.0 and ead.normalize_score(9.0, norm) == 1.0
    h = ead.normalize_map(np.array([[-1.0, 1.0], [2.0, 4.0]]), norm)
    assert h.dtype == np.float32 and h.tolist() == [[0.0, 0.5], [1.0, 1.0]]
    assert ead.scale([1.0, 1.0], 1.0, 1.0).tolist() == [0.0, 0.0]  # bornes égales : pas de division par 0


def test_auroc(monkeypatch):
    t = _trainer(monkeypatch)
    assert t.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert t.auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert t.auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert t.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert t.auroc([0.1, 0.2], [0, 0]) is None


def test_train_steps(monkeypatch):
    t = _trainer(monkeypatch)
    monkeypatch.delenv(t.STEPS_ENV, raising=False)
    assert t.train_steps() == t.DEFAULT_STEPS
    monkeypatch.setenv(t.STEPS_ENV, "25")
    assert t.train_steps() == 25
    monkeypatch.setenv(t.STEPS_ENV, "0")
    with pytest.raises(ValueError):
        t.train_steps()


def test_paths_outside_cwd(mini_data, monkeypatch, tmp_path):
    t = _trainer(monkeypatch)
    assert t.imagenette_dir() == tmp_path / "data" / "imagenette"
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    assert t.pretrained_dir() == tmp_path / "torch" / "anomalib" / "pre_trained"


def test_datasets_exclude_holdout(mini_data, monkeypatch):
    t = _trainer(monkeypatch)
    train, val = t.datasets("widget")
    holdout = splits.holdout_paths("widget")
    assert [p.name for p in train] == ["000.png", "001.png", "002.png"]
    assert all(p.parent.name == "good" and "train" in p.parts for p in train)
    assert len(val) == 3 and not {it.path.resolve() for it in val} & holdout
    leak = mini_data / "test" / "crack" / "001.png"
    monkeypatch.setattr(splits, "train_images", lambda cat: train + [leak])
    with pytest.raises(splits.HoldoutLeakError):
        t.datasets("widget")


def test_train_and_predict(mini_data, monkeypatch, tmp_path, capsys, request):
    """Entraînement de 2 étapes sur CPU (professeur aléatoire, aucun téléchargement), puis inférence."""
    pytest.importorskip("anomalib")
    import anomalib.data.utils as adu

    t = _trainer(monkeypatch)
    rng = np.random.default_rng(1)
    for rel in ("n01/a.JPEG", "n02/b.JPEG"):
        p = tmp_path / "data" / "imagenette" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        Image.fromarray(rng.integers(0, 256, (40, 48, 3), dtype=np.uint8)).save(p, format="JPEG")

    def no_download(*args, **kwargs):
        raise AssertionError("téléchargement interdit dans les tests")

    monkeypatch.setattr(adu, "download_and_extract", no_download)
    monkeypatch.setattr(t, "load_teacher", lambda model, *a, **k: None)
    monkeypatch.setattr(t, "NUM_WORKERS", 0)
    monkeypatch.setattr(ead, "TEACHER_OUT_CHANNELS", 16)  # modèle allégé pour le CPU, relu depuis le fichier
    torch = pytest.importorskip("torch")
    request.addfinalizer(lambda n=torch.get_num_threads(): torch.set_num_threads(n))
    torch.set_num_threads(2)  # évite la surréservation de threads sur une machine partagée

    monkeypatch.setenv(t.STEPS_ENV, "2")
    loaded: list[Path] = []
    real_load = t.load_images
    monkeypatch.setattr(t, "load_images", lambda paths, size: loaded.extend(paths) or real_load(paths, size))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    out = t.train("widget", batch_size=4)

    assert "imposée à 1 (demandé 4)" in capsys.readouterr().out
    assert out == weights.model_dir("efficientad", "widget") and (out / ead.CHECKPOINT).is_file()
    assert not list(cwd.iterdir()) and not list(out.glob("*.part"))
    used = {Path(p).resolve() for p in loaded}
    assert used and not used & splits.holdout_paths("widget")
    assert used == {p.resolve() for p in splits.train_images("widget")} | {
        it.path.resolve() for it in splits.items("widget", "val")}
    meta = weights.read_meta("efficientad", "widget")
    assert meta["library"] == "anomalib" and meta["library_version"]
    assert meta["train_steps"] == 2 and meta["train_batch_size"] == 1
    assert 0.0 <= meta["threshold"] <= 1.0 and set(meta["val_metrics"]) == {"f1", "auroc", "auroc_pixel"}

    det = ead.EfficientAdDetector()
    det.load()
    image = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    res = det.predict(image, "widget")
    assert 0.0 <= res.score <= 1.0 and res.boxes == [] and res.model_name == "efficientad"
    assert res.heatmap.shape == (40, 50) and 0.0 <= res.heatmap.min() <= res.heatmap.max() <= 1.0
    assert det.predict(image, "widget").score == pytest.approx(res.score)  # déterministe en eval
    det.unload()
    assert det._models == {}
    assert not list(cwd.iterdir())
