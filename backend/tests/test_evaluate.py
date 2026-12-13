"""scripts/evaluate.py : métriques sur le holdout, cas null, chauffe exclue, fichier relu par l'API.

Données synthétiques dans tmp_path : chaque image porte son identifiant (canal 0), le score attendu
(canal 1) et la zone défectueuse (canal 2, identique au masque). Le détecteur sonde relit ces canaux
et note les images reçues : on vérifie ainsi qu'il ne voit que le holdout.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspector import benchmark, weights
from inspector.core import registry
from inspector.core.result import Result

# Dossier backend/ (pour importer scripts/evaluate.py).
BACKEND = Path(__file__).resolve().parents[1]
# Clés d'une ligne au schéma de inspector.benchmark.
ROW_KEYS = {"model", "family", "dataset", "hardware", "auroc_image", "auroc_pixel", "f1", "latency_ms",
            "needs_defect_images", "per_category"}


@pytest.fixture
def ev(monkeypatch):
    """Module scripts/evaluate.py, importé depuis le dossier des scripts."""
    monkeypatch.syspath_prepend(str(BACKEND / "scripts"))
    import evaluate

    return evaluate


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Données, découpages, poids et benchmark dans tmp_path ; registre vide."""
    monkeypatch.setenv("INSPECTOR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("INSPECTOR_SPLITS_DIR", str(tmp_path / "splits"))
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path / "weights"))
    monkeypatch.setenv("INSPECTOR_BENCHMARK_PATH", str(tmp_path / "results" / "benchmark.json"))
    monkeypatch.setattr(registry, "_FACTORIES", {})
    return tmp_path


class Probe:
    """Détecteur sonde : score et heatmap lus dans l'image, images reçues notées."""

    family = "Test"
    needs_defect_images = False

    def __init__(self, name="probe", invert=False, heat=True, latency=None, fail=False, fail_load=False,
                 devices=("cpu",)):
        self.name = name
        self.invert = invert
        self.heat = heat
        self.latency = latency or (lambda i: 1.0)
        self.fail = fail
        self.fail_load = fail_load
        self.devices = list(devices)
        self.device = None
        self.seen = []
        self.count = {}
        self.loads = 0
        self.unloads = 0
        self.active = set()  # catégories chargées depuis le dernier load()
        self.max_active = 0

    def load(self):
        self.loads += 1
        if self.fail_load:
            raise RuntimeError("chargement impossible")
        self.device = self.devices[(self.loads - 1) % len(self.devices)]

    def unload(self):
        self.unloads += 1
        self.active.clear()
        self.device = None

    def predict(self, image, category):
        if self.fail:
            raise RuntimeError("panne simulée")
        assert self.device is not None, "predict sans load()"
        self.active.add(category)
        self.max_active = max(self.max_active, len(self.active))
        self.seen.append((category, int(image[0, 0, 0])))
        i = self.count.get(category, 0)
        self.count[category] = i + 1
        s = float(image[0, 0, 1]) / 255
        s = 1 - s if self.invert else s
        heat = image[..., 2].astype(np.float32) / 255 if self.heat else None
        return Result(score=s, is_defect=s >= 0.5, heatmap=heat, latency_ms=self.latency(i),
                      model_name=self.name)


def _png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def make_category(root: Path, size: int, cat: str, val, holdout, write_masks=True) -> None:
    """Écrit images, masques et découpage d'une catégorie.

    val et holdout : listes de (défaut, identifiant, score) ; "good" pour une image saine.
    """
    split = {"category": cat, "val": {}, "holdout": {}}
    for subset, entries in (("val", val), ("holdout", holdout)):
        for defect, ident, score in entries:
            rel = f"test/{defect}/{ident:03d}.png"
            zone = np.zeros((size, size), dtype=np.uint8)
            if defect != "good":
                zone[: size // 4, : size // 4] = 255
                if write_masks:
                    _png(root / "data" / "mvtec" / cat / "ground_truth" / defect / f"{ident:03d}_mask.png", zone)
            img = np.zeros((size, size, 3), dtype=np.uint8)
            img[..., 0] = ident
            img[..., 1] = round(score * 255)
            img[..., 2] = zone
            _png(root / "data" / "mvtec" / cat / rel, img)
            split[subset].setdefault(defect, []).append(rel)
    (root / "splits").mkdir(parents=True, exist_ok=True)
    (root / "splits" / f"{cat}.json").write_text(json.dumps(split), encoding="utf-8")


# Holdout standard : 3 sains, 4 défauts, scores séparables ; val : identifiants >= 100.
HOLDOUT = [("good", 1, 0.1), ("good", 2, 0.2), ("good", 3, 0.3),
           ("scratch", 4, 0.7), ("scratch", 5, 0.8), ("scratch", 6, 0.9), ("scratch", 7, 0.95)]
VAL = [("good", 101, 0.9), ("scratch", 102, 0.1)]


def _weights(model: str, cat: str, threshold=0.5) -> None:
    weights.write_meta(model, cat, library="test", library_version=None, threshold=threshold, val_metrics={})


def _register(ev, monkeypatch, *probes) -> None:
    """Remplace register_available : enregistre les sondes (même instance à chaque get)."""
    def fake():
        for p in probes:
            registry.register(p.name, lambda p=p: p)
        return [p.name for p in probes]

    monkeypatch.setattr(ev, "register_available", fake)


def test_auroc(ev):
    assert ev.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert ev.auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert ev.auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert ev.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert ev.auroc([0.1, 0.2], [0, 0]) is None
    assert ev.auroc([0.1, 0.2], [1, 1]) is None


def test_f1_at_given_threshold(ev):
    # seuil 0,5 : TP 2, FP 1, FN 1
    assert ev.f1_at([0.1, 0.6, 0.7, 0.4, 0.9], [0, 0, 1, 1, 1], 0.5) == pytest.approx(2 / 3)
    assert ev.f1_at([0.1, 0.9], [0, 1], 0.5) == 1.0
    assert ev.f1_at([0.1, 0.9], [0, 1], None) is None
    assert ev.f1_at([0.1, 0.9], [0, 0], 0.5) is None
    assert ev.f1_at([0.1, 0.2], [1, 1], 0.5) == 0.0


def test_mean_or_none(ev):
    assert ev.mean_or_none([0.5, 1.0]) == 0.75
    assert ev.mean_or_none([0.5, None]) is None
    assert ev.mean_or_none([]) is None


def test_only_holdout_images_reach_detector(ev, env):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    probe = Probe()
    registry.register("probe", lambda: probe)
    ev.evaluate_model("probe", ["alpha"], log=lambda s: None)
    assert sorted(i for _, i in probe.seen) == [i for _, i, _ in HOLDOUT]
    assert all(i < 100 for _, i in probe.seen)
    assert probe.device is None  # déchargé après l'évaluation


def test_overlap_between_val_and_holdout_refused(ev, env):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL + [("good", 1, 0.1)], HOLDOUT)
    with pytest.raises(ValueError, match="val et holdout"):
        ev.holdout_items("alpha")


def test_perfect_and_inverted_detectors(ev, env):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    _weights("inverse", "alpha")
    registry.register("probe", lambda: Probe())
    registry.register("inverse", lambda: Probe("inverse", invert=True))
    row, detail = ev.evaluate_model("probe", ["alpha"], log=lambda s: None)
    assert (row["auroc_image"], row["auroc_pixel"], row["f1"]) == (1.0, 1.0, 1.0)
    assert row["per_category"] == {"alpha": 1.0} and row["hardware"] == "cpu"
    assert detail["alpha"]["threshold"] == 0.5 and detail["alpha"]["n_defect"] == 4
    row, _ = ev.evaluate_model("inverse", ["alpha"], log=lambda s: None)
    assert row["auroc_image"] == 0.0
    assert row["f1"] == 0.0  # tous les défauts sous le seuil


def test_f1_uses_val_threshold_not_recalibrated(ev, env):
    holdout = [("good", 1, 0.1), ("good", 2, 0.6), ("scratch", 3, 0.7), ("scratch", 4, 0.4),
               ("scratch", 5, 0.9)]
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, holdout)
    _weights("probe", "alpha", threshold=0.5)
    registry.register("probe", lambda: Probe())
    row, _ = ev.evaluate_model("probe", ["alpha"], log=lambda s: None)
    assert row["f1"] == round(2 / 3, 4)  # recalibré sur le holdout, il vaudrait 6/7


def test_warmup_excluded_from_latency(ev, env):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    registry.register("probe", lambda: Probe(latency=lambda i: 1000.0 if i < ev.WARMUP else 10.0))
    row, detail = ev.evaluate_model("probe", ["alpha"], log=lambda s: None)
    assert row["latency_ms"] == 10.0 and detail["alpha"]["latency_ms"] == 10.0


def test_latency_null_with_too_few_images(ev, env):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT[:2] + HOLDOUT[3:6])  # 5 images
    _weights("probe", "alpha")
    registry.register("probe", lambda: Probe())
    row, _ = ev.evaluate_model("probe", ["alpha"], log=lambda s: None)
    assert row["latency_ms"] is None
    assert row["auroc_image"] == 1.0


def test_null_metrics(ev, env):
    # beta : holdout sans défaut (une seule classe) ; gamma : masque manquant ; delta : sans seuil
    make_category(env, ev.PIXEL_SIZE, "beta", VAL, HOLDOUT[:3])
    make_category(env, ev.PIXEL_SIZE, "gamma", VAL, HOLDOUT, write_masks=False)
    make_category(env, ev.PIXEL_SIZE, "delta", VAL, HOLDOUT)
    for cat in ("beta", "gamma"):
        _weights("probe", cat)
    meta = weights.model_dir("probe", "delta")
    meta.mkdir(parents=True)
    (meta / weights.META).write_text(json.dumps({"model": "probe", "category": "delta"}), encoding="utf-8")
    registry.register("probe", lambda: Probe())
    registry.register("boxes", lambda: Probe("boxes", heat=False))
    _weights("boxes", "delta")

    _, d = ev.evaluate_model("probe", ["beta", "gamma", "delta"], log=lambda s: None)
    assert d["beta"]["auroc_image"] is None and d["beta"]["auroc_pixel"] is None and d["beta"]["f1"] is None
    assert d["gamma"]["auroc_image"] == 1.0 and d["gamma"]["auroc_pixel"] is None
    assert d["delta"]["f1"] is None and d["delta"]["threshold"] is None and d["delta"]["auroc_image"] == 1.0

    row, d = ev.evaluate_model("boxes", ["delta"], log=lambda s: None)
    assert row["auroc_pixel"] is None and row["auroc_image"] == 1.0 and row["f1"] == 1.0


def test_row_aggregation_strict(ev, env):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    make_category(env, ev.PIXEL_SIZE, "beta", VAL, HOLDOUT[:3])
    for cat in ("alpha", "beta"):
        _weights("probe", cat)
    registry.register("probe", lambda: Probe())
    row, _ = ev.evaluate_model("probe", ["alpha", "beta"], log=lambda s: None)
    assert row["per_category"] == {"alpha": 1.0, "beta": None}
    assert row["auroc_image"] is None and row["f1"] is None  # moyenne partielle refusée
    assert row["latency_ms"] == 1.0  # 2 mesures gardées sur alpha, aucune sur beta


def test_main_writes_benchmark_read_by_api(ev, env, monkeypatch):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    make_category(env, ev.PIXEL_SIZE, "beta", VAL, HOLDOUT)
    for cat in ("alpha", "beta"):
        _weights("probe", cat)
    probe = Probe()
    _register(ev, monkeypatch, probe)
    assert ev.main([]) == 0
    rows, message = benchmark.load_rows()
    assert message == "" and len(rows) == 1
    row = rows[0]
    assert set(row) == ROW_KEYS
    assert row["model"] == "probe" and row["dataset"] == ev.DATASET and row["family"] == "Test"
    assert row["needs_defect_images"] is False and row["hardware"] == "cpu"
    assert row["per_category"] == {"alpha": 1.0, "beta": 1.0}
    data = json.loads((env / "results" / "benchmark.json").read_text(encoding="utf-8"))
    assert data["subset"] == "holdout" and data["per_category_metric"] == "auroc_image"
    assert set(data["details"]["probe"]) == {"alpha", "beta"}


def test_main_filters_and_merge(ev, env, monkeypatch):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    make_category(env, ev.PIXEL_SIZE, "beta", VAL, HOLDOUT)
    for cat in ("alpha", "beta"):
        _weights("probe", cat)
        _weights("other", cat)
    a, b = Probe(), Probe("other")
    _register(ev, monkeypatch, a, b)
    out = env / "out.json"
    assert ev.main(["--models", "other", "--output", str(out)]) == 0
    assert ev.main(["--models", "probe", "--categories", "beta", "--output", str(out), "--merge"]) == 0
    rows = json.loads(out.read_text(encoding="utf-8"))["rows"]
    assert [r["model"] for r in rows] == ["other", "probe"]
    assert rows[1]["per_category"] == {"beta": 1.0}
    assert {c for c, _ in a.seen} == {"beta"}
    assert ev.main(["--models", "probe", "--output", str(out)]) == 0  # sans --merge : remplacé
    assert [r["model"] for r in json.loads(out.read_text(encoding="utf-8"))["rows"]] == ["probe"]


def test_main_nothing_to_evaluate(ev, env, monkeypatch, capsys):
    _register(ev, monkeypatch)
    assert ev.main([]) == 1
    assert "Aucun détecteur" in capsys.readouterr().err

    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    _register(ev, monkeypatch, Probe())
    assert ev.main(["--categories", "beta"]) == 1
    assert "Rien à évaluer" in capsys.readouterr().err
    assert not (env / "results" / "benchmark.json").exists()
    with pytest.raises(SystemExit):
        ev.main(["--models", "inconnu"])


def test_main_failed_model_keeps_others(ev, env, monkeypatch):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    _weights("broken", "alpha")
    _register(ev, monkeypatch, Probe(), Probe("broken", fail=True))
    assert ev.main([]) == 1
    rows, _ = benchmark.load_rows()
    assert [r["model"] for r in rows] == ["probe"]


def test_one_category_loaded_at_a_time(ev, env):
    cats = ["alpha", "beta", "gamma"]
    for cat in cats:
        make_category(env, ev.PIXEL_SIZE, cat, VAL, HOLDOUT)
        _weights("probe", cat)
    probe = Probe()
    registry.register("probe", lambda: probe)
    ev.evaluate_model("probe", cats, log=lambda s: None)
    assert probe.loads == probe.unloads == len(cats)
    assert probe.max_active == 1 and probe.device is None


def test_unload_even_if_load_fails(ev, env):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    probe = Probe(fail_load=True)
    registry.register("probe", lambda: probe)
    with pytest.raises(RuntimeError, match="chargement"):
        ev.evaluate_model("probe", ["alpha"], log=lambda s: None)
    assert probe.loads == probe.unloads == 1


def test_mixed_hardware_gives_null(ev, env):
    for cat in ("alpha", "beta"):
        make_category(env, ev.PIXEL_SIZE, cat, VAL, HOLDOUT)
        _weights("probe", cat)
    registry.register("probe", lambda: Probe(devices=("cuda", "cpu")))
    row, detail = ev.evaluate_model("probe", ["alpha", "beta"], log=lambda s: None)
    assert detail["alpha"]["hardware"] == "gpu" and detail["beta"]["hardware"] == "cpu"
    assert row["hardware"] is None


def test_model_without_weights_skipped(ev, env, monkeypatch, capsys):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    zero_shot = Probe("clipstral")  # enregistré sans poids, comme Clipstral
    _register(ev, monkeypatch, Probe(), zero_shot)
    assert ev.main([]) == 0
    assert "clipstral" in capsys.readouterr().err
    rows, _ = benchmark.load_rows()
    assert [r["model"] for r in rows] == ["probe"]
    assert zero_shot.loads == 0


def test_real_registry_ignores_fake_mode(ev, env, monkeypatch, capsys):
    monkeypatch.setenv("INSPECTOR_FAKE", "1")
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    assert ev.main([]) == 1  # aucun poids : rien à évaluer
    names = registry.available()
    assert not any(n.startswith("fake") for n in names)
    assert set(names) <= {"clipstral"}  # seul détecteur enregistrable sans poids
    assert not (env / "results" / "benchmark.json").exists()


def test_merge_with_unreadable_file_warns(ev, env, monkeypatch, capsys):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    _register(ev, monkeypatch, Probe())
    out = env / "out.json"
    out.write_text("{pas du json", encoding="utf-8")
    assert ev.main(["--merge", "--output", str(out)]) == 0
    assert "illisible" in capsys.readouterr().err
    assert [r["model"] for r in json.loads(out.read_text(encoding="utf-8"))["rows"]] == ["probe"]


def test_failed_model_keeps_previous_row(ev, env, monkeypatch, capsys):
    make_category(env, ev.PIXEL_SIZE, "alpha", VAL, HOLDOUT)
    _weights("probe", "alpha")
    _weights("broken", "alpha")
    broken = Probe("broken", invert=True)
    _register(ev, monkeypatch, Probe(), broken)
    assert ev.main([]) == 0
    broken.fail = True
    assert ev.main([]) == 1  # sans --merge
    assert "ligne précédente" in capsys.readouterr().err
    rows, _ = benchmark.load_rows()
    assert {r["model"]: r["auroc_image"] for r in rows} == {"broken": 0.0, "probe": 1.0}
    data = json.loads((env / "results" / "benchmark.json").read_text(encoding="utf-8"))
    assert set(data["details"]) == {"broken", "probe"}
