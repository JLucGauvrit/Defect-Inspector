"""PatchCore : import léger, prétraitement, normalisation, coreset, entraînement et rechargement.

Le vrai réseau n'est jamais construit : `patchcore.build_model` est remplacé par un modèle factice
qui a la même interface que le `PatchcoreModel` d'anomalib (aucun téléchargement).
"""
import json
import os
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspector import weights
from inspector.data import splits
from inspector.detectors import patchcore

# Dossier backend/ (pour importer scripts/train_patchcore.py).
BACKEND = Path(__file__).resolve().parents[1]
# Bibliothèques lourdes qui ne doivent pas être importées par un simple import du détecteur.
HEAVY = {"torch", "torchvision", "anomalib", "timm", "lightning"}


@pytest.fixture
def trainer(monkeypatch):
    """Module scripts/train_patchcore.py, importé depuis le dossier des scripts."""
    monkeypatch.syspath_prepend(str(BACKEND / "scripts"))
    import train_patchcore

    return train_patchcore


def _png(path: Path, arr: np.ndarray) -> None:
    """Écrit `arr` en PNG à `path`, dossiers parents compris."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _good(rng) -> np.ndarray:
    """Image saine 32x32 : gris uniforme légèrement bruité."""
    return np.clip(128 + rng.normal(0, 3, (32, 32, 3)), 0, 255).astype(np.uint8)


def _defect(rng, side: int = 12) -> np.ndarray:
    """Image saine avec un carré blanc de côté `side` (le défaut)."""
    a = _good(rng)
    a[8:8 + side, 10:10 + side] = 255
    return a


@pytest.fixture
def widget(tmp_path, monkeypatch):
    """Catégorie « widget » de vraies petites images : 6 saines en train, val et holdout de 2 + 2."""
    rng = np.random.default_rng(0)
    data, split_dir = tmp_path / "data", tmp_path / "splits"
    cat = data / "mvtec" / "widget"
    for i in range(6):
        _png(cat / "train" / "good" / f"{i:03d}.png", _good(rng))
    for i in range(4):
        _png(cat / "test" / "good" / f"{i:03d}.png", _good(rng))
        _png(cat / "test" / "crack" / f"{i:03d}.png", _defect(rng))
        mask = np.zeros((32, 32), np.uint8)
        mask[8:20, 10:22] = 255
        _png(cat / "ground_truth" / "crack" / f"{i:03d}_mask.png", mask)
    split_dir.mkdir()
    (split_dir / "widget.json").write_text(json.dumps({
        "category": "widget",
        "val": {"good": ["test/good/000.png", "test/good/001.png"],
                "crack": ["test/crack/000.png", "test/crack/001.png"]},
        "holdout": {"good": ["test/good/002.png", "test/good/003.png"],
                    "crack": ["test/crack/002.png", "test/crack/003.png"]}}))
    monkeypatch.setenv("INSPECTOR_DATA_DIR", str(data))
    monkeypatch.setenv("INSPECTOR_SPLITS_DIR", str(split_dir))
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path / "weights"))
    monkeypatch.setattr(patchcore, "IMAGE_SIZE", 32)
    return cat


@pytest.fixture
def fake_model(monkeypatch):
    """Remplace `patchcore.build_model` par un PatchCore factice ; rend la liste des appels."""
    torch = pytest.importorskip("torch")
    F = torch.nn.functional
    Out = namedtuple("Out", "pred_score anomaly_map")

    class FakePatchcore(torch.nn.Module):
        """Patchs : grille 4x4 de moyennes RVB ; distance au plus proche voisin de la banque."""

        def __init__(self):
            """Banque de mémoire vide, comme un modèle neuf."""
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 1)  # un paramètre, comme l'extracteur réel
            self.register_buffer("memory_bank", torch.empty(0))
            self.embedding_store = []

        def _load_from_state_dict(self, state_dict, prefix, *args):  # comme DynamicBufferMixin
            """Redimensionne la banque avant de charger le state_dict."""
            key = prefix + "memory_bank"
            if key in state_dict:
                self.memory_bank.resize_(state_dict[key].shape)
            super()._load_from_state_dict(state_dict, prefix, *args)

        def forward(self, x):
            """Entraînement : stocke les patchs ; évaluation : score image et carte d'anomalie."""
            f = F.adaptive_avg_pool2d(x, 4)
            b = f.shape[0]
            emb = f.permute(0, 2, 3, 1).reshape(-1, 3)
            if self.training:
                self.embedding_store.append(emb)
                return emb
            d = torch.cdist(emb, self.memory_bank).min(1).values.reshape(b, 1, 4, 4)
            return Out(d.reshape(b, -1).amax(1), F.interpolate(d, size=x.shape[-2:], mode="bilinear"))

    calls = []

    def build(pre_trained, **kwargs):
        """Note `pre_trained` et rend un modèle factice neuf."""
        calls.append(pre_trained)
        return FakePatchcore()

    monkeypatch.setattr(patchcore, "build_model", build)
    return calls


# Sans torch

def test_import_is_light():
    """Importer le détecteur et le script d'entraînement ne charge ni torch, ni anomalib, ni timm."""
    code = ("import sys, inspector.detectors.patchcore, train_patchcore; "
            f"heavy = sorted({{m.split('.')[0] for m in sys.modules}} & {HEAVY!r}); "
            "assert not heavy, heavy")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(BACKEND / "src"), str(BACKEND / "scripts")])}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_detector_attributes():
    """Nom, famille et besoin d'images défectueuses du détecteur PatchCore."""
    d = patchcore.PatchCoreDetector()
    assert (d.name, d.family, d.needs_defect_images) == ("patchcore", "Banque de mémoire", False)


def test_preprocess():
    """preprocess redimensionne, normalise (ImageNet), accepte les niveaux de gris et refuse 4 canaux."""
    x = patchcore.preprocess(np.full((40, 50, 3), 255, np.uint8), 16)
    assert x.shape == (3, 16, 16) and x.dtype == np.float32
    np.testing.assert_allclose(x[:, 0, 0], (1 - patchcore.MEAN) / patchcore.STD, rtol=1e-5)
    assert patchcore.preprocess(np.zeros((8, 8), np.uint8), 8).shape == (3, 8, 8)  # niveaux de gris
    with pytest.raises(ValueError):
        patchcore.preprocess(np.zeros((8, 8, 4), np.uint8), 8)


def test_normalize():
    """normalize ramène linéairement [min, max] à [0, 1] en bornant, y compris si min == max."""
    np.testing.assert_allclose(patchcore.normalize([0.0, 1.0, 2.0, 5.0], 1.0, 3.0), [0, 0, 0.5, 1])
    assert patchcore.normalize(2.0, 1.0, 1.0) == 1.0 and patchcore.normalize(0.5, 1.0, 1.0) == 0.0


def test_auroc(trainer):
    """AUROC : cas parfait, inversé, ex aequo, intermédiaire, et None sans les deux classes."""
    assert trainer.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert trainer.auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert trainer.auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert trainer.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert trainer.auroc([0.1, 0.2], [1, 1]) is None


def test_coreset_ratio_env(trainer, monkeypatch):
    """Proportion du coreset : 0,1 par défaut, lue dans l'environnement, refusée si nulle."""
    monkeypatch.delenv(trainer.CORESET_ENV, raising=False)
    assert trainer.coreset_ratio() == 0.1
    monkeypatch.setenv(trainer.CORESET_ENV, "0.02")
    assert trainer.coreset_ratio() == 0.02
    monkeypatch.setenv(trainer.CORESET_ENV, "0")
    with pytest.raises(ValueError):
        trainer.coreset_ratio()


def test_train_refuses_holdout(trainer, widget, monkeypatch):
    """Une image du holdout parmi les images d'entraînement arrête tout avant de construire le modèle."""
    leak = widget / "test" / "crack" / "002.png"
    monkeypatch.setattr(splits, "train_images", lambda cat: [widget / "train" / "good" / "000.png", leak])
    monkeypatch.setattr(patchcore, "build_model", lambda **kw: pytest.fail("modèle construit malgré la fuite"))
    with pytest.raises(splits.HoldoutLeakError):
        trainer.train("widget", batch_size=2)
    assert not weights.has_weights("patchcore", "widget")


# Avec torch (modèle factice)

def test_coreset_indices(trainer):
    """Le coreset glouton choisit un patch par groupe éloigné, et tous les patchs à la proportion 1."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(1)
    centers = torch.eye(3, 200) * 100  # 3 groupes très éloignés, dimension > PROJECTION_DIM
    x = torch.cat([c + 0.1 * torch.randn(50, 200, generator=g) for c in centers]).half()
    idx = trainer.coreset_indices(x, 0.02, "cpu")  # int(150 * 0.02) = 3
    assert len(idx) == 3 and len(set(idx.tolist())) == 3
    assert sorted(int(i) // 50 for i in idx) == [0, 1, 2]  # un centre par groupe
    assert trainer.coreset_indices(x, 1.0, "cpu").tolist() == list(range(150))


def test_train_and_reload(trainer, widget, fake_model, monkeypatch):
    """Entraînement sans holdout, poids et meta.json complets, puis rechargement et prédiction par le détecteur."""
    seen = []
    real_load = patchcore.load_image
    monkeypatch.setattr(patchcore, "load_image", lambda p: seen.append(Path(p).resolve()) or real_load(p))

    out = trainer.train("widget", batch_size=4)

    # images utilisées : toutes celles de train/good et de val, aucune du holdout
    train_val = {p.resolve() for p in splits.train_images("widget")} | {
        it.path.resolve() for it in splits.items("widget", "val")}
    assert set(seen) == train_val and not set(seen) & splits.holdout_paths("widget")
    assert fake_model == [True]  # réseau pré-entraîné à l'entraînement

    assert out == weights.model_dir("patchcore", "widget")
    assert (out / patchcore.CHECKPOINT).is_file() and not list(out.glob("*.part"))
    meta = weights.read_meta("patchcore", "widget")
    assert meta["library"] == "anomalib" and 0.0 <= meta["threshold"] <= 1.0
    assert meta["val_metrics"]["f1"] == 1.0 and meta["val_metrics"]["auroc_image"] == 1.0
    assert 0.0 <= meta["val_metrics"]["auroc_pixel"] <= 1.0
    assert meta["memory_bank_size"] == int(6 * 16 * 0.1) and meta["image_size"] == 32
    n = meta["normalization"]
    assert n["image_min"] < n["image_max"] and n["pixel_min"] < n["pixel_max"]

    # rechargement par le détecteur, sans réseau pré-entraîné
    monkeypatch.setattr(patchcore.PatchCoreDetector, "_setup", lambda self: None)
    det = patchcore.PatchCoreDetector()
    det.load()
    rng = np.random.default_rng(1)
    bad = det.predict(_defect(rng, side=16), "widget")  # défaut plus grand que ceux de val
    good = det.predict(_good(rng), "widget")
    other_size = det.predict(np.asarray(Image.fromarray(_defect(rng)).resize((48, 40))), "widget")
    assert fake_model == [True, False]  # rechargé une seule fois, pre_trained=False
    for res in (bad, good, other_size):
        assert 0.0 <= res.score <= 1.0 and res.model_name == "patchcore" and res.boxes == []
        assert res.heatmap.min() >= 0.0 and res.heatmap.max() <= 1.0
    assert other_size.heatmap.shape == (40, 48) and good.heatmap.shape == (32, 32)
    assert bad.is_defect and not good.is_defect and bad.score > good.score
    det.unload()
    assert det._models == {}


def test_real_model_reload_without_download(monkeypatch):
    """Vrai `PatchcoreModel` d'anomalib, poids aléatoires : rechargement d'un state_dict sans réseau.

    resnet18 (couches layer2 et layer3, 128 + 256 canaux) remplace wide_resnet50_2 pour tenir dans la
    mémoire des tests ; le mécanisme (pre_trained=False, banque redimensionnée) est le même.
    """
    pytest.importorskip("anomalib")
    import torch

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # tout téléchargement échouerait
    dst = patchcore.build_model(pre_trained=False, backbone="resnet18")
    state = dict(dst.state_dict())
    bank = torch.randn(7, 384)
    state["memory_bank"] = bank
    dst.load_state_dict(state)  # banque vide redimensionnée au chargement
    assert torch.equal(dst.memory_bank, bank)
    dst.eval()
    with torch.inference_mode():
        out = dst(torch.zeros(1, 3, 64, 64))
    assert out.pred_score.shape == (1,) and out.anomaly_map.shape == (1, 1, 64, 64)
