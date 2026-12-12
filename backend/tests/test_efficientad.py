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
    """Catégorie « widget » en vraies images : 2 saines de train, val et holdout avec sains et défauts."""
    rng = np.random.default_rng(0)
    data, split_dir = tmp_path / "data", tmp_path / "splits"
    cat = data / "mvtec" / "widget"
    for rel in ("train/good/000.png", "train/good/001.png", "test/good/000.png",
                "test/good/001.png", "test/crack/000.png", "test/crack/001.png"):
        _png(cat / rel, rng)
    for rel in ("ground_truth/crack/000_mask.png", "ground_truth/crack/001_mask.png"):
        _png(cat / rel, rng, mask=True)
    split_dir.mkdir()
    (split_dir / "widget.json").write_text(json.dumps({
        "category": "widget",
        "val": {"good": ["test/good/000.png"], "crack": ["test/crack/000.png"]},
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


def _fake_download(calls, n_images=3, fail_at=None, teacher_files=("small",)):
    """Remplace `_download` : écrit des fichiers factices, peut s'interrompre (aucun réseau)."""
    def download(dest, archive):
        calls.append((dest, archive))
        if archive == "teacher":
            for size in teacher_files:
                p = dest / "efficientad_pretrained_weights" / f"pretrained_teacher_{size}.pth"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"w")
            return
        for i in range(n_images):
            if i == fail_at:
                raise OSError("connexion coupée")
            p = dest / "imagenette2" / "train" / "n01" / f"{i}.JPEG"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
    return download


def _no_download(dest, archive):
    raise AssertionError(f"téléchargement inattendu de {archive}")


def test_imagenette_interrupted_download_is_not_reused(mini_data, monkeypatch):
    t = _trainer(monkeypatch)
    monkeypatch.setattr(t, "IMAGENETTE_MIN_IMAGES", 3)
    root = t.imagenette_dir()
    part = root.with_name("imagenette.part")
    calls = []
    monkeypatch.setattr(t, "_download", _fake_download(calls, fail_at=1))
    with pytest.raises(OSError):
        t.penalty_images(root)
    assert not root.exists() and part.is_dir()  # extraction partielle restée dans .part
    monkeypatch.setattr(t, "_download", _fake_download(calls))
    paths = t.penalty_images(root)
    assert len(paths) == 3 and all(root in p.parents for p in paths) and not part.exists()
    assert calls == [(part, "imagenette"), (part, "imagenette")]
    monkeypatch.setattr(t, "_download", _no_download)  # complet : relu sans téléchargement
    assert t.penalty_images(root) == paths


def test_imagenette_partial_dir_is_downloaded_again(mini_data, monkeypatch):
    t = _trainer(monkeypatch)
    monkeypatch.setattr(t, "IMAGENETTE_MIN_IMAGES", 3)
    root = t.imagenette_dir()
    old = root / "imagenette2" / "train" / "n09" / "old.JPEG"  # ancienne extraction interrompue
    old.parent.mkdir(parents=True)
    old.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(t, "_download", _fake_download(calls))
    paths = t.penalty_images(root)
    assert len(paths) == 3 and not old.exists() and len(calls) == 1


def test_incomplete_archive_is_rejected(mini_data, monkeypatch):
    t = _trainer(monkeypatch)
    monkeypatch.setattr(t, "IMAGENETTE_MIN_IMAGES", 3)
    root = t.imagenette_dir()
    monkeypatch.setattr(t, "_download", _fake_download([], n_images=2))
    with pytest.raises(RuntimeError, match="2 images"):
        t.penalty_images(root)
    assert not root.exists() and not root.with_name("imagenette.part").exists()


def test_teacher_weights_partial_extraction(monkeypatch, tmp_path):
    t = _trainer(monkeypatch)
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    target = t.pretrained_dir() / "efficientad"
    (target / "efficientad_pretrained_weights").mkdir(parents=True)  # dossier sans .pth : interrompu
    calls = []
    monkeypatch.setattr(t, "_download", _fake_download(calls))
    path = t.teacher_path("small")
    assert path == target / "efficientad_pretrained_weights" / "pretrained_teacher_small.pth"
    assert path.read_bytes() == b"w" and len(calls) == 1
    assert not target.with_name("efficientad.part").exists()
    monkeypatch.setattr(t, "_download", _no_download)
    assert t.teacher_path("small") == path  # complet : relu sans téléchargement
    monkeypatch.setattr(t, "_download", _fake_download(calls))  # l'archive ne contient pas medium
    with pytest.raises(RuntimeError, match="pretrained_teacher_medium"):
        t.teacher_path("medium")


def test_retrain_removes_old_meta_first(mini_data, monkeypatch):
    pytest.importorskip("torch")
    t = _trainer(monkeypatch)
    weights.write_meta("efficientad", "widget", library="anomalib", library_version="2.9.0", threshold=0.5,
                       val_metrics={})

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(ead, "build_model", stop)  # arrêt juste après le début de l'entraînement
    with pytest.raises(Stop):
        t.train("widget", batch_size=1)
    assert not weights.has_weights("efficientad", "widget")


def test_missing_checkpoint_is_weights_missing(mini_data, monkeypatch):
    weights.write_meta("efficientad", "widget", library="anomalib", library_version="2.9.0", threshold=0.5,
                       val_metrics={})
    det = ead.EfficientAdDetector()
    monkeypatch.setattr(det, "_setup", lambda: None)
    det.load()
    with pytest.raises(weights.WeightsMissingError, match="efficientad/widget"):
        det.predict(np.zeros((8, 8, 3), np.uint8), "widget")


def test_datasets_exclude_holdout(mini_data, monkeypatch):
    t = _trainer(monkeypatch)
    train, val = t.datasets("widget")
    holdout = splits.holdout_paths("widget")
    assert [p.name for p in train] == ["000.png", "001.png"]
    assert all(p.parent.name == "good" and "train" in p.parts for p in train)
    assert len(val) == 2 and not {it.path.resolve() for it in val} & holdout
    leak = mini_data / "test" / "crack" / "001.png"
    monkeypatch.setattr(splits, "train_images", lambda cat: train + [leak])
    with pytest.raises(splits.HoldoutLeakError):
        t.datasets("widget")


def test_train_and_predict(mini_data, monkeypatch, tmp_path, capsys, request):
    """Entraînement d'une étape sur CPU (professeur aléatoire, aucun téléchargement), puis inférence."""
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
    monkeypatch.setattr(t, "IMAGENETTE_MIN_IMAGES", 2)
    monkeypatch.setattr(t, "NUM_WORKERS", 0)
    monkeypatch.setattr(ead, "TEACHER_OUT_CHANNELS", 16)  # modèle allégé pour le CPU, relu depuis le fichier
    torch = pytest.importorskip("torch")
    request.addfinalizer(lambda n=torch.get_num_threads(): torch.set_num_threads(n))
    torch.set_num_threads(2)  # évite la surréservation de threads sur une machine partagée

    monkeypatch.setenv(t.STEPS_ENV, "1")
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
    assert meta["train_steps"] == 1 and meta["train_batch_size"] == 1
    assert 0.0 <= meta["threshold"] <= 1.0 and set(meta["val_metrics"]) == {"f1", "auroc_image", "auroc_pixel"}

    det = ead.EfficientAdDetector()
    det.load()
    image = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    res = det.predict(image, "widget")
    assert 0.0 <= res.score <= 1.0 and res.boxes == [] and res.model_name == "efficientad"
    assert res.heatmap.shape == (40, 50) and 0.0 <= res.heatmap.min() <= res.heatmap.max() <= 1.0
    det.unload()
    assert det._models == {}
    assert not list(cwd.iterdir())
