"""Clipstral (zéro-shot) : prompts, softmax, choix du périphérique, repli CPU, calibration sans holdout.

Le vrai modèle Mistral n'est jamais téléchargé : `_from_pretrained` est remplacé par un faux modèle
qui juge « endommagée » une image claire et « saine » une image sombre.
"""
import importlib
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from inspector import weights
from inspector.core import registry
from inspector.data import splits
from inspector.detectors import clipstral

BACKEND = Path(__file__).resolve().parents[1]
WHITE = np.full((32, 48, 3), 255, np.uint8)
BLACK = np.zeros((32, 48, 3), np.uint8)


@pytest.fixture
def weights_root(tmp_path, monkeypatch):
    root = tmp_path / "weights"
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(root))
    return root


@pytest.fixture
def mini_data(tmp_path, monkeypatch):
    """Catégories « widget_part » et « gadget » : images saines noires, défectueuses blanches."""
    from PIL import Image

    data, split_dir = tmp_path / "data", tmp_path / "splits"
    split_dir.mkdir()
    for cat in ("widget_part", "gadget"):
        root = data / "mvtec" / cat
        for rel, img in (("train/good/000.png", BLACK), ("test/good/000.png", BLACK),
                         ("test/good/001.png", BLACK), ("test/good/002.png", BLACK),
                         ("test/crack/000.png", WHITE), ("test/crack/001.png", WHITE),
                         ("test/crack/002.png", WHITE)):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(root / rel)
        (split_dir / f"{cat}.json").write_text(json.dumps({
            "category": cat,
            "val": {"good": ["test/good/000.png", "test/good/001.png"],
                    "crack": ["test/crack/000.png", "test/crack/001.png"]},
            "holdout": {"good": ["test/good/002.png"], "crack": ["test/crack/002.png"]}}))
    monkeypatch.setenv("INSPECTOR_DATA_DIR", str(data))
    monkeypatch.setenv("INSPECTOR_SPLITS_DIR", str(split_dir))
    return data / "mvtec" / "widget_part"


@pytest.fixture
def fake_hub(monkeypatch):
    """Remplace le chargement depuis le Hub ; rend la liste des appels (périphérique, dtype)."""
    torch = pytest.importorskip("torch")
    calls = {"load": [], "texts": []}

    class FakeModel:
        logit_scale = torch.tensor([math.log(100.0)])

        def get_text_features(self, input_ids, attention_mask=None):
            return torch.nn.functional.one_hot(input_ids[:, 0], 2).float()  # saine [1, 0], endommagée [0, 1]

        def get_image_features(self, pixels):
            b = float(pixels[0].float().mean())
            return torch.nn.functional.normalize(torch.tensor([[1.0 - b + 1e-3, b + 1e-3]]), dim=-1)

    def tokenizer(texts, padding, return_tensors):
        calls["texts"].append(list(texts))
        ids = torch.tensor([[int("damaged" in t), 2] for t in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def processor(image):
        a = np.asarray(image, dtype=np.float32) / 255.0
        return {"pixel_values": [torch.from_numpy(a).permute(2, 0, 1)]}

    def from_pretrained(device, dtype):
        calls["load"].append((device, dtype))
        return FakeModel(), tokenizer, processor

    monkeypatch.setattr(clipstral, "_from_pretrained", from_pretrained)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return calls


@pytest.fixture
def fake_gpu(monkeypatch):
    """Simule un GPU (sans bfloat16 natif) dont la VRAM libre est réglable."""
    torch = pytest.importorskip("torch")
    vram = {"free": 8 * 1024**3}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (vram["free"], 8 * 1024**3))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    return vram


# Sans torch (CI)

def test_import_without_heavy_libs():
    code = ("import sys; sys.path.insert(0, 'scripts'); import inspector.detectors.clipstral, train_clipstral; "
            "heavy = [m for m in ('torch', 'transformers', 'torchvision') if m in sys.modules]; "
            "assert not heavy, heavy")
    env = {**os.environ, "PYTHONPATH": str(BACKEND / "src")}
    r = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_prompts():
    assert clipstral.readable("metal_nut") == "metal nut"
    assert clipstral.prompts("metal_nut") == ["a photo of a flawless metal nut", "a photo of a damaged metal nut"]
    assert clipstral.prompts("screw") == ["a photo of a flawless screw", "a photo of a damaged screw"]


def test_damaged_probability():
    assert clipstral.damaged_probability([0.2, 0.2], 100.0) == pytest.approx(0.5)
    hi = clipstral.damaged_probability([0.1, 0.3], 100.0)
    lo = clipstral.damaged_probability([0.3, 0.1], 100.0)
    assert 0.99 < hi <= 1.0 and 0.0 <= lo < 0.01 and hi + lo == pytest.approx(1.0)
    assert clipstral.damaged_probability([0.1, 0.12], 14.3) == pytest.approx(1 / (1 + math.exp(-14.3 * 0.02)))
    assert 0.0 <= clipstral.damaged_probability([-1e6, 1e6], 1e3) <= 1.0  # pas de débordement
    with pytest.raises(ValueError, match="DTYPE"):
        clipstral.damaged_probability([float("nan"), 0.1], 100.0)


def test_choose_dtype_and_device(monkeypatch):
    monkeypatch.delenv(clipstral.DTYPE_ENV, raising=False)
    assert clipstral.choose_dtype("cuda", True) == "bfloat16"
    assert clipstral.choose_dtype("cuda", False) == "float16"
    assert clipstral.choose_dtype("cpu", False) == "bfloat16"
    monkeypatch.setenv(clipstral.DTYPE_ENV, "float32")
    assert clipstral.choose_dtype("cuda", True) == "float32"
    monkeypatch.setenv(clipstral.DTYPE_ENV, "int8")
    with pytest.raises(ValueError):
        clipstral.choose_dtype("cpu", False)

    need = clipstral.weights_bytes("float16") + clipstral.VRAM_MARGIN
    assert clipstral.choose_device(False, None, "float16") == "cpu"
    assert clipstral.choose_device(True, need, "float16") == "cuda"
    assert clipstral.choose_device(True, need - 1, "float16") == "cpu"
    assert clipstral.choose_device(True, 2 * 1024**3, "float16") == "cpu"  # MX350 du poste de dev


def test_revision_pinned(monkeypatch):
    monkeypatch.delenv(clipstral.REVISION_ENV, raising=False)
    assert len(clipstral.revision()) == 40 and clipstral.revision() == clipstral.DEFAULT_REVISION
    monkeypatch.setenv(clipstral.REVISION_ENV, "abc123")
    assert clipstral.revision() == "abc123"


def test_registered_without_weights(weights_root, monkeypatch):
    import inspector.detectors as det

    monkeypatch.setattr(registry, "_FACTORIES", {})
    assert "clipstral" in det.register_available()
    assert registry.get("clipstral").family == "Zero-shot"


def test_auroc(monkeypatch):
    monkeypatch.syspath_prepend(str(BACKEND / "scripts"))
    tc = importlib.import_module("train_clipstral")
    assert tc.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert tc.auroc([0.5, 0.5], [0, 1]) == 0.5
    assert tc.auroc([0.1, 0.2], [0, 0]) is None


# Faux modèle (torch requis)

def test_predict_with_fake_model(mini_data, weights_root, fake_hub):
    det = clipstral.ClipstralDetector()
    det.load()
    white = det.predict(WHITE, "widget_part")
    black = det.predict(BLACK, "widget_part")
    det.predict(WHITE, "gadget")
    assert 0.9 < white.score <= 1.0 and white.is_defect          # seuil par défaut 0,5 sans meta.json
    assert 0.0 <= black.score < 0.1 and not black.is_defect
    assert white.heatmap is None and white.boxes == [] and white.model_name == "clipstral"
    assert len(fake_hub["load"]) == 1                               # un seul modèle pour toutes les catégories
    assert fake_hub["texts"] == [clipstral.prompts("widget_part"), clipstral.prompts("gadget")]  # une fois chacune
    det.unload()
    assert det._clip is None and det._models == {}


def test_threshold_from_meta(mini_data, weights_root, fake_hub):
    weights.write_meta("clipstral", "widget_part", library="transformers", library_version=None,
                       threshold=0.9, val_metrics={})
    det = clipstral.ClipstralDetector()
    det.load()
    res = det.predict(np.full((8, 8, 3), 128, np.uint8), "widget_part")
    assert 0.5 < res.score < 0.9 and not res.is_defect  # défaut au seuil 0,5, sain au seuil calibré


def test_cpu_fallback_low_vram(mini_data, weights_root, fake_hub, fake_gpu, monkeypatch, caplog):
    monkeypatch.delenv(clipstral.DTYPE_ENV, raising=False)
    fake_gpu["free"] = 1024**3  # 1 Go libre : les poids en float16 n'entrent pas
    det = clipstral.ClipstralDetector()
    det.load()
    assert det.device == "cuda"
    with caplog.at_level(logging.WARNING, logger="inspector"):
        det.predict(WHITE, "widget_part")
    assert fake_hub["load"] == [("cpu", "bfloat16")] and det.device == "cpu"
    assert "VRAM libre insuffisante" in caplog.text


def test_gpu_when_vram_suffices(mini_data, weights_root, fake_hub, fake_gpu, monkeypatch):
    monkeypatch.delenv(clipstral.DTYPE_ENV, raising=False)
    det = clipstral.ClipstralDetector()
    det.load()
    clip = det._ensure_model()  # sans prepare : aucun tenseur envoyé sur un GPU qui n'existe pas
    assert fake_hub["load"] == [("cuda", "float16")] and det.device == "cuda" and clip["device"] == "cuda"


def test_cpu_fallback_on_oom(mini_data, weights_root, fake_hub, fake_gpu, monkeypatch, caplog):
    import torch

    monkeypatch.delenv(clipstral.DTYPE_ENV, raising=False)
    real = clipstral._from_pretrained

    def flaky(device, dtype):
        if device == "cuda":
            fake_hub["load"].append((device, dtype))
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(device, dtype)

    monkeypatch.setattr(clipstral, "_from_pretrained", flaky)
    det = clipstral.ClipstralDetector()
    det.load()
    with caplog.at_level(logging.WARNING, logger="inspector"):
        res = det.predict(WHITE, "widget_part")
    assert fake_hub["load"] == [("cuda", "float16"), ("cpu", "bfloat16")] and det.device == "cpu"
    assert "mémoire GPU épuisée" in caplog.text and 0.0 <= res.score <= 1.0


def test_calibration_without_holdout(mini_data, weights_root, fake_hub, monkeypatch):
    from PIL import Image

    monkeypatch.syspath_prepend(str(BACKEND / "scripts"))
    tc = importlib.import_module("train_clipstral")
    opened = []
    real_open = Image.open
    monkeypatch.setattr(Image, "open", lambda p, *a, **k: opened.append(Path(p)) or real_open(p, *a, **k))

    out = tc.train("widget_part", batch_size=4)
    assert out == weights.model_dir("clipstral", "widget_part")
    assert sorted(p.name for p in out.iterdir()) == ["meta.json"]  # aucun poids, seulement meta.json
    holdout = splits.holdout_paths("widget_part")
    assert opened and not {p.resolve() for p in opened} & holdout
    assert {p.resolve() for p in opened} == {it.path.resolve() for it in splits.items("widget_part", "val")}
    meta = weights.read_meta("clipstral", "widget_part")
    assert meta["library"] == "transformers" and 0.0 <= meta["threshold"] <= 1.0
    assert meta["revision"] == clipstral.revision() and meta["hf_model"] == clipstral.MODEL_ID
    assert set(meta["val_metrics"]) == {"f1", "precision", "recall", "auroc_image"}
    assert meta["val_metrics"]["f1"] == 1.0 and meta["val_metrics"]["auroc_image"] == 1.0
    assert meta["prompts"] == clipstral.prompts("widget_part")


def test_calibration_refuses_holdout(mini_data, weights_root, fake_hub, monkeypatch):
    monkeypatch.syspath_prepend(str(BACKEND / "scripts"))
    tc = importlib.import_module("train_clipstral")
    real_items = splits.items
    monkeypatch.setattr(splits, "items", lambda cat, subset: real_items(cat, "holdout"))  # val corrompu
    with pytest.raises(splits.HoldoutLeakError):
        tc.train("widget_part", batch_size=4)
    assert fake_hub["load"] == [] and not weights.has_weights("clipstral", "widget_part")


def test_vram_needed(mini_data, weights_root, fake_hub, fake_gpu, monkeypatch):
    """VRAM annoncée : poids float16 et marge avant chargement sur GPU, 0 sur CPU ou une fois chargé."""
    monkeypatch.delenv(clipstral.DTYPE_ENV, raising=False)
    det = clipstral.ClipstralDetector()
    det.load()
    assert det.vram_needed("widget_part") == clipstral.weights_bytes("float16") + clipstral.VRAM_MARGIN
    det._ensure_model()
    assert det.vram_needed("widget_part") == 0
    det.unload()
    det.load()
    det.device = "cpu"
    assert det.vram_needed("widget_part") == 0


def test_cache_evicts_others_instead_of_cpu_fallback(mini_data, weights_root, fake_hub, fake_gpu, monkeypatch):
    """Détecteur résident qui occupe la VRAM : le cache le décharge, Clipstral se charge sur GPU et non sur CPU."""
    from inspector.pipeline import resident

    monkeypatch.delenv(clipstral.DTYPE_ENV, raising=False)

    class Hog:
        """Détecteur qui occupe 6 Go de VRAM tant qu'il est chargé."""

        name, family, needs_defect_images = "hog", "Test", False

        def load(self):
            fake_gpu["free"] -= 6 * 1024**3

        def unload(self):
            fake_gpu["free"] += 6 * 1024**3

        def predict(self, image, category):
            return None

    def load_category(self, category, path):  # sans tenseur envoyé sur un GPU qui n'existe pas
        self._ensure_model()
        return {}

    monkeypatch.setattr(clipstral.ClipstralDetector, "_load_category", load_category)
    monkeypatch.setattr(clipstral.ClipstralDetector, "_infer", lambda self, state, image, category: (0.5, None, []))
    monkeypatch.setattr(registry, "_FACTORIES", {"hog": Hog, "clipstral": clipstral.ClipstralDetector})
    cache = resident.DetectorCache(max_loaded=4)
    cache.predict("hog", WHITE, "widget_part")  # 2 Go libres : sans éviction, Clipstral partirait sur CPU
    cache.predict("clipstral", WHITE, "widget_part")
    assert fake_hub["load"] == [("cuda", "float16")] and cache.names() == ["clipstral"]
    cache.clear()
