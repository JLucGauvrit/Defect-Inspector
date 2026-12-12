"""Détecteurs gardés chargés entre les requêtes : un seul chargement, éviction LRU, mémoire épuisée, unload."""
import gc
import sys
import threading
import time
import weakref

import numpy as np
import pytest

from inspector import weights
from inspector.core import registry
from inspector.core.result import Result
from inspector.detectors import base
from inspector.pipeline import graph as g
from inspector.pipeline import resident

from test_socle import mini_data, weights_root  # noqa: F401  (fixtures)

IMG = np.zeros((8, 8, 3), np.uint8)


class Probe:
    """Détecteur qui compte ses chargements et déchargements, et peut échouer à la demande."""

    #: journal partagé : (événement, nom), dans l'ordre
    events: list = []
    #: détecteurs chargés en même temps (VRAM simulée)
    resident: set = set()
    #: prédictions en cours, tous détecteurs confondus, et leur maximum observé
    running, max_running = 0, 0

    def __init__(self, name, fail=None, capacity=None):
        """fail : exception levée par predict ; capacity : nombre de détecteurs chargés au-delà duquel
        predict manque de mémoire."""
        self.name, self.family, self.needs_defect_images = name, "Test", False
        self.fail, self.capacity = fail, capacity

    def load(self):
        """Note le chargement."""
        Probe.events.append(("load", self.name))
        Probe.resident.add(self.name)

    def unload(self):
        """Note le déchargement."""
        Probe.events.append(("unload", self.name))
        Probe.resident.discard(self.name)

    def predict(self, image, category):
        """Résultat fixe, ou l'erreur demandée ; mémoire épuisée si trop de détecteurs sont chargés."""
        Probe.running += 1
        Probe.max_running = max(Probe.max_running, Probe.running)
        try:
            time.sleep(0.001)
            if self.capacity is not None and len(Probe.resident) > self.capacity:
                raise MemoryError("VRAM simulée pleine")
            if self.fail is not None and category == "bad":
                raise self.fail
            return Result(score=0.1, is_defect=False, heatmap=None, boxes=[], latency_ms=1.0,
                          model_name=self.name)
        finally:
            Probe.running -= 1


def count(kind, name=None):
    """Nombre d'événements `kind` (pour `name` si donné)."""
    return sum(1 for k, n in Probe.events if k == kind and (name is None or n == name))


@pytest.fixture
def probes(monkeypatch):
    """Registre de trois sondes a, b, c, et un journal vide."""
    Probe.events, Probe.resident, Probe.running, Probe.max_running = [], set(), 0, 0
    instances = {}

    def factory(name, **kw):
        def make():
            instances[name] = Probe(name, **kw)
            return instances[name]
        return make

    monkeypatch.setattr(registry, "_FACTORIES", {n: factory(n) for n in "abc"})
    return factory, instances


def test_one_load_for_many_requests(probes):
    """N requêtes successives sur le même modèle : un seul load, aucun unload."""
    cache = resident.DetectorCache(max_loaded=2)
    for _ in range(5):
        assert cache.predict("a", IMG, "x").model_name == "a"
    assert count("load", "a") == 1 and count("unload") == 0
    assert cache.names() == ["a"]


def test_graph_infer_reuses_detector(probes, monkeypatch):
    """graph.infer et graph.run passent par le cache du processus : le modèle n'est chargé qu'une fois."""
    from test_core import chain

    monkeypatch.setattr(resident, "CACHE", resident.DetectorCache(max_loaded=4))
    g.infer("a", IMG, "x")
    g.infer("a", IMG, "x")
    g.run(chain("a", 0.0, "a"), IMG, "x")  # détecteur puis classifieur : même modèle
    assert count("load", "a") == 1 and count("unload") == 0
    with pytest.raises(g.UnknownModelError):
        g.infer("absent", IMG, "x")


def test_lru_eviction(probes):
    """Borne 2 : charger un troisième modèle décharge le moins récemment utilisé."""
    cache = resident.DetectorCache(max_loaded=2)
    cache.predict("a", IMG, "x")
    cache.predict("b", IMG, "x")
    cache.predict("a", IMG, "x")  # a devient le plus récent
    cache.predict("c", IMG, "x")
    assert cache.names() == ["a", "c"]
    assert count("unload") == 1 and count("unload", "b") == 1
    assert Probe.events.index(("unload", "b")) < Probe.events.index(("load", "c"))  # place faite avant
    cache.clear()
    assert cache.names() == [] and Probe.resident == set()


def test_out_of_memory_unloads_others_then_retries(probes, monkeypatch):
    """Mémoire épuisée : tous les détecteurs sont déchargés, puis un seul nouvel essai réussit."""
    factory, _ = probes
    monkeypatch.setitem(registry._FACTORIES, "c", factory("c", capacity=1))
    cache = resident.DetectorCache(max_loaded=3)
    cache.predict("a", IMG, "x")
    cache.predict("b", IMG, "x")
    assert cache.predict("c", IMG, "x").model_name == "c"
    assert cache.names() == ["c"] and Probe.resident == {"c"}
    assert count("load", "c") == 2  # rechargé seul après le déchargement général


def test_out_of_memory_twice_raises_and_leaves_nothing(probes, monkeypatch):
    """Mémoire encore épuisée au nouvel essai : l'erreur remonte et rien ne reste chargé."""
    factory, _ = probes
    monkeypatch.setitem(registry._FACTORIES, "c", factory("c", capacity=0))
    cache = resident.DetectorCache(max_loaded=3)
    cache.predict("a", IMG, "x")
    with pytest.raises(MemoryError):
        cache.predict("c", IMG, "x")
    assert cache.names() == [] and Probe.resident == set()


def test_predict_error_keeps_detector_loaded(probes, monkeypatch):
    """Une erreur ordinaire de predict remonte ; le détecteur reste chargé et sert la requête suivante."""
    factory, _ = probes
    monkeypatch.setitem(registry._FACTORIES, "a", factory("a", fail=ValueError("image refusée")))
    cache = resident.DetectorCache(max_loaded=2)
    with pytest.raises(ValueError, match="refusée"):
        cache.predict("a", IMG, "bad")
    assert cache.names() == ["a"]
    assert cache.predict("a", IMG, "x").model_name == "a"
    assert count("load", "a") == 1 and count("unload") == 0


def test_load_error_is_not_cached(probes, monkeypatch):
    """Un load raté n'est pas gardé : l'état partiel est déchargé et la requête suivante réessaie."""
    calls = []

    class Broken(Probe):
        def load(self):
            calls.append("load")
            if len(calls) == 1:
                raise RuntimeError("bibliothèque absente")
            super().load()

    monkeypatch.setitem(registry._FACTORIES, "a", lambda: Broken("a"))
    cache = resident.DetectorCache(max_loaded=2)
    with pytest.raises(RuntimeError, match="absente"):
        cache.predict("a", IMG, "x")
    assert cache.names() == [] and count("unload", "a") == 1
    assert cache.predict("a", IMG, "x").model_name == "a" and calls == ["load", "load"]


def test_replaced_or_removed_factory_is_unloaded(probes, monkeypatch):
    """Un détecteur remplacé ou retiré du registre est déchargé au prochain accès au cache."""
    factory, instances = probes
    cache = resident.DetectorCache(max_loaded=3)
    cache.predict("a", IMG, "x")
    cache.predict("b", IMG, "x")
    old_a = instances["a"]
    monkeypatch.setitem(registry._FACTORIES, "a", factory("a"))
    monkeypatch.delitem(registry._FACTORIES, "b")
    cache.predict("a", IMG, "x")
    assert instances["a"] is not old_a and cache.names() == ["a"]
    assert count("unload", "a") == 1 and count("unload", "b") == 1


class Gpu:
    """VRAM simulée : 8 unités, chaque sonde chargée en occupe 3 ; `big` en annonce 3 avant son premier predict."""

    total, per_model = 8, 3

    @classmethod
    def free(cls):
        """VRAM libre selon les sondes chargées (sans compter `big` tant qu'il n'a rien chargé)."""
        return cls.total - cls.per_model * len(Probe.resident - {"big"})


class Big(Probe):
    """Comme Clipstral : charge son modèle au premier predict, et annonce la VRAM qu'il lui faudra."""

    def __init__(self, name):
        super().__init__(name)
        self.device = None

    def vram_needed(self, category):
        """3 unités tant que le modèle n'est pas chargé, 0 ensuite."""
        return 0 if self.device else Gpu.per_model

    def predict(self, image, category):
        """Choisit GPU si la VRAM libre suffit, CPU sinon (repli silencieux, sans erreur)."""
        if self.device is None:
            self.device = "cuda" if Gpu.free() >= Gpu.per_model else "cpu"
        return super().predict(image, category)


def test_announced_vram_evicts_others_before_loading(probes, monkeypatch):
    """VRAM annoncée insuffisante : les autres détecteurs sont déchargés (LRU) avant le chargement sur GPU."""
    monkeypatch.setitem(registry._FACTORIES, "big", lambda: Big("big"))
    monkeypatch.setattr(resident, "free_vram", Gpu.free)
    cache = resident.DetectorCache(max_loaded=4)
    cache.predict("a", IMG, "x")
    cache.predict("b", IMG, "x")  # 6 unités sur 8 occupées : 2 libres
    cache.predict("big", IMG, "x")
    big = cache._loaded["big"][1]
    assert big.device == "cuda"  # pas de repli CPU
    assert cache.names() == ["b", "big"] and count("unload", "a") == 1 and count("unload", "b") == 0
    cache.predict("big", IMG, "x")  # modèle déjà chargé : plus rien à libérer
    assert cache.names() == ["b", "big"]


def test_announced_vram_without_gpu_evicts_nothing(probes, monkeypatch):
    """Sans GPU (VRAM libre inconnue), ou si la VRAM suffit, aucune éviction : le détecteur décide seul."""
    monkeypatch.setitem(registry._FACTORIES, "big", lambda: Big("big"))
    cache = resident.DetectorCache(max_loaded=4)
    monkeypatch.setattr(resident, "free_vram", lambda: None)
    cache.predict("a", IMG, "x")
    cache.predict("big", IMG, "x")
    monkeypatch.setattr(resident, "free_vram", lambda: 100)
    cache.predict("b", IMG, "x")
    assert cache.names() == ["a", "big", "b"] and count("unload") == 0


def test_free_vram_without_torch(monkeypatch):
    """free_vram n'importe pas torch : None s'il ne l'a jamais été."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert resident.free_vram() is None and "torch" not in sys.modules


def test_unknown_model_is_keyerror(probes):
    """Modèle absent du registre : KeyError, rien de chargé."""
    cache = resident.DetectorCache(max_loaded=2)
    with pytest.raises(KeyError, match="absent"):
        cache.predict("absent", IMG, "x")
    assert cache.names() == []


def test_concurrent_requests_are_serialized(probes):
    """Requêtes concurrentes sur un même cache : un seul chargement, jamais deux prédictions à la fois."""
    cache = resident.DetectorCache(max_loaded=1)
    errors = []

    def work(name):
        try:
            for _ in range(10):
                cache.predict(name, IMG, "x")
        except Exception as exc:  # pragma: no cover (échec rapporté par l'assertion)
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in "aab"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert Probe.max_running == 1
    assert len(cache.names()) == 1


def test_max_loaded_from_env(monkeypatch):
    """INSPECTOR_MAX_LOADED fixe la borne ; vide : 4 ; valeur invalide : ValueError."""
    monkeypatch.delenv(resident.MAX_LOADED_ENV, raising=False)
    assert resident.max_loaded_from_env() == resident.DEFAULT_MAX_LOADED == 4
    monkeypatch.setenv(resident.MAX_LOADED_ENV, "2")
    assert resident.DetectorCache().max_loaded == 2
    for bad in ("0", "-1", "deux"):
        monkeypatch.setenv(resident.MAX_LOADED_ENV, bad)
        with pytest.raises(ValueError, match=resident.MAX_LOADED_ENV):
            resident.max_loaded_from_env()
    with pytest.raises(ValueError):
        resident.DetectorCache(max_loaded=0)


def test_is_out_of_memory():
    """MemoryError et « CUDA out of memory » comptent comme mémoire épuisée, pas une erreur ordinaire."""
    assert resident.is_out_of_memory(MemoryError())
    assert resident.is_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not resident.is_out_of_memory(RuntimeError("shape mismatch"))
    assert not resident.is_out_of_memory(ValueError("out of memory"))


def test_is_out_of_memory_torch():
    """torch.cuda.OutOfMemoryError est reconnue (test sauté sans torch, comme en CI)."""
    torch = pytest.importorskip("torch")
    assert resident.is_out_of_memory(torch.cuda.OutOfMemoryError("plein"))


# --- unload rend vraiment les références ---

class Model:
    """Objet modèle factice, observable par weakref."""


class Weighty(base.CategoryDetector):
    """Détecteur réel minimal : un modèle par catégorie, et un objet partagé gardé par _setup."""

    name, family = "weighty", "Test"

    def __init__(self):
        """Aucun objet partagé avant load()."""
        super().__init__()
        self.shared = None

    def _setup(self):
        """Objet partagé par les catégories (comme le modèle de Clipstral)."""
        self.shared = Model()

    def _load_category(self, category, path):
        """Un modèle neuf par catégorie."""
        if category == "boom":
            raise RuntimeError("poids corrompus")
        return {"model": Model()}

    def _infer(self, state, image, category):
        """Score fixe ; lève une erreur pour l'image toute blanche."""
        if image.min() == 255:
            raise ValueError("image saturée")
        return 0.2, None, []

    def _release(self):
        """Oublie l'objet partagé."""
        self.shared = None


@pytest.fixture
def weighty(mini_data, weights_root, monkeypatch):  # noqa: F811
    """Détecteur `weighty` enregistré seul, avec poids pour widget et pour boom (poids illisibles)."""
    split = mini_data.parents[2] / "splits"
    (split / "boom.json").write_text((split / "widget.json").read_text().replace("widget", "boom"))
    for cat in ("widget", "boom"):
        weights.write_meta("weighty", cat, library="test", library_version=None, threshold=0.5,
                           val_metrics={})
    monkeypatch.setattr(registry, "_FACTORIES", {"weighty": Weighty})
    return Weighty


def test_unload_drops_every_reference(weighty):
    """Après unload et un ramasse-miettes, modèle par catégorie et objet partagé sont détruits."""
    det = weighty()
    det.load()
    det.predict(IMG, "widget")
    model, shared = weakref.ref(det._models["widget"]["model"]), weakref.ref(det.shared)
    assert model() is not None and shared() is not None
    det.unload()
    gc.collect()
    assert model() is None and shared() is None
    assert det.device is None and det._models == {} and det._meta == {}
    with pytest.raises(RuntimeError, match="load"):  # périphérique oublié : load() requis à nouveau
        det.predict(IMG, "widget")


def test_evict_destroys_detector(weighty):
    """Éviction depuis le cache : le détecteur et son modèle ne sont plus référencés nulle part."""
    cache = resident.DetectorCache(max_loaded=1)
    cache.predict("weighty", IMG, "widget")
    det = weakref.ref(cache._loaded["weighty"][1])
    model = weakref.ref(det()._models["widget"]["model"])
    assert cache.evict("weighty") and not cache.evict("weighty")
    gc.collect()
    assert det() is None and model() is None


def test_real_detector_stays_consistent_after_errors(weighty):
    """Erreur d'inférence ou de chargement d'une catégorie : le détecteur garde ses états valides."""
    cache = resident.DetectorCache(max_loaded=1)
    cache.predict("weighty", IMG, "widget")
    det = cache._loaded["weighty"][1]
    model = det._models["widget"]["model"]
    with pytest.raises(ValueError, match="saturée"):
        cache.predict("weighty", np.full((8, 8, 3), 255, np.uint8), "widget")
    with pytest.raises(RuntimeError, match="corrompus"):  # _load_category échoue
        cache.predict("weighty", IMG, "boom")
    with pytest.raises(LookupError):  # catégorie sans découpage
        cache.predict("weighty", IMG, "inconnue")
    assert set(det._models) == {"widget"} and det._models["widget"]["model"] is model
    assert cache.predict("weighty", IMG, "widget").score == pytest.approx(0.2)
    assert cache._loaded["weighty"][1] is det  # jamais rechargé


# --- libération de la mémoire ---

def test_trim_heap_never_raises(monkeypatch):
    """trim_heap : True sous Linux glibc (images Docker), False ailleurs, sans jamais lever."""
    assert base.trim_heap() is sys.platform.startswith("linux")
    monkeypatch.setattr(sys, "platform", "win32")
    assert base.trim_heap() is False
    monkeypatch.setattr(sys, "platform", "linux")
    import ctypes

    def missing(_):
        raise OSError("libc introuvable")

    monkeypatch.setattr(ctypes, "CDLL", missing)
    assert base.trim_heap() is False


def test_free_memory_does_not_import_torch(monkeypatch):
    """free_memory n'importe pas torch s'il ne l'a jamais été (détecteurs factices, CI)."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    base.free_memory()
    assert "torch" not in sys.modules
