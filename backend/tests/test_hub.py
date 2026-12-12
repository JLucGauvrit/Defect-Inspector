"""Synchronisation des poids avec le Hugging Face Hub, sur un dépôt simulé (aucun accès réseau)."""
import json
import os
import shutil
import sys

import pytest

from inspector import hub, weights
from inspector.core import registry
from inspector.detectors.base import CategoryDetector


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """Dépôt simulé : un dossier local qui joue le rôle du Hub."""
    root = tmp_path / "remote"
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path / "local"))
    monkeypatch.setenv("INSPECTOR_WEIGHTS_REPO", "test/weights")
    calls = []

    def list_files(repo, rev):
        """Fichiers du dépôt simulé."""
        assert (repo, rev) == ("test/weights", "main")
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    def remote_meta(repo, rev, model, category):
        """meta.json publié dans le dépôt simulé."""
        return (root / model / category / weights.META).read_bytes()

    def download(repo, rev, model, category, dest_root):
        """Copie le dossier publié et note le téléchargement."""
        calls.append((model, category))
        shutil.copytree(root / model / category, dest_root / model / category, dirs_exist_ok=True)

    monkeypatch.setattr(hub, "_list_files", list_files)
    monkeypatch.setattr(hub, "_remote_meta", remote_meta)
    monkeypatch.setattr(hub, "_download_folder", download)
    return root, calls


def publish(root, model, category, trained_at="2026-12-01", blob=b"poids"):
    """Publie dans le dépôt simulé un dossier de poids complet (fichier de poids et meta.json)."""
    d = root / model / category
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.bin").write_bytes(blob)
    (d / weights.META).write_text(json.dumps({"model": model, "threshold": 0.5, "trained_at": trained_at}))


def test_remote_pairs_need_meta():
    """Seuls les dossiers <modèle>/<catégorie> qui contiennent un meta.json comptent (cachés et profonds exclus)."""
    files = ["README.md", "patchcore/screw/meta.json", "patchcore/screw/model.ckpt",
             "yolo11n/carpet/best.pt", ".incoming/x/meta.json", "a/b/c/meta.json"]
    assert hub.remote_pairs(files) == [("patchcore", "screw")]


def test_pull_downloads_missing_then_nothing(remote):
    """pull télécharge les dossiers absents, puis ne refait rien quand tout est à jour."""
    remote, calls = remote
    publish(remote, "patchcore", "screw")
    publish(remote, "yolo11n", "carpet")
    (remote / "README.md").write_text("fiche")
    assert hub.pull() == [("patchcore", "screw"), ("yolo11n", "carpet")]
    assert (weights.model_dir("patchcore", "screw") / "model.bin").read_bytes() == b"poids"
    assert weights.categories_with_weights("yolo11n") == ["carpet"]
    assert hub.pull() == []                        # à jour : rien n'est retéléchargé
    assert calls == [("patchcore", "screw"), ("yolo11n", "carpet")]
    assert not (weights.weights_dir() / hub.INCOMING).exists()


def test_pull_replaces_changed_and_keeps_local_only(remote):
    """Une version publiée plus récente remplace tout le dossier ; un dossier absent du dépôt est gardé."""
    remote, _ = remote
    publish(remote, "patchcore", "screw")
    hub.pull()
    stale = weights.model_dir("patchcore", "screw") / "stale.bin"
    stale.write_bytes(b"ancien fichier")
    weights.write_meta("efficientad", "carpet", library="t", library_version=None, threshold=0.5,
                       val_metrics={})                         # entraîné sur place, absent du dépôt
    publish(remote, "patchcore", "screw", trained_at="2026-12-10", blob=b"nouveaux")
    assert hub.pull(models=["patchcore"]) == [("patchcore", "screw")]
    assert (weights.model_dir("patchcore", "screw") / "model.bin").read_bytes() == b"nouveaux"
    assert not stale.exists()                                   # dossier remplacé en entier
    assert weights.has_weights("efficientad", "carpet")         # jamais supprimé


def test_pull_rejects_incomplete_download(remote, monkeypatch):
    """Un téléchargement sans meta.json est refusé et n'installe rien."""
    remote, _ = remote
    publish(remote, "patchcore", "screw")
    monkeypatch.setattr(hub, "_download_folder", lambda *a: None)
    with pytest.raises(RuntimeError, match="incomplet"):
        hub.pull()
    assert not weights.has_weights("patchcore", "screw")


def test_sync_survives_unreachable_hub(monkeypatch, tmp_path):
    """Hub injoignable : sync sort en 0, ou en 1 avec --strict."""
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path))

    def offline(repo, rev):
        """Simule une coupure réseau."""
        raise OSError("réseau injoignable")

    monkeypatch.setattr(hub, "_list_files", offline)
    monkeypatch.setattr(registry, "_FACTORIES", {})
    assert hub.main(["sync", "--no-warmup"]) == 0
    assert hub.main(["sync", "--no-warmup", "--strict"]) == 1


def local_meta(model, category, trained_at):
    """Crée un dossier de poids local, entraîné à la date `trained_at`."""
    d = weights.model_dir(model, category)
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.bin").write_bytes(b"local")
    (d / weights.META).write_text(json.dumps({"model": model, "threshold": 0.5, "trained_at": trained_at}))


def test_pull_keeps_newer_local_weights(remote):
    """Des poids locaux plus récents que la version publiée sont gardés, puis remplacés par une plus récente."""
    remote, calls = remote
    local_meta("patchcore", "screw", "2026-12-20T10:00:00+00:00")   # entraîné sur place, non publié
    publish(remote, "patchcore", "screw", trained_at="2026-12-15T10:00:00+00:00")
    assert hub.pull() == [] and calls == []
    assert (weights.model_dir("patchcore", "screw") / "model.bin").read_bytes() == b"local"
    publish(remote, "patchcore", "screw", trained_at="2026-12-25", blob=b"publie")  # sans fuseau : UTC
    assert hub.pull() == [("patchcore", "screw")]
    assert (weights.model_dir("patchcore", "screw") / "model.bin").read_bytes() == b"publie"


def test_pull_replaces_unreadable_local_meta(remote):
    """Un meta.json local illisible est remplacé par la version publiée."""
    remote, _ = remote
    d = weights.model_dir("patchcore", "screw")
    d.mkdir(parents=True)
    (d / weights.META).write_text("{corrompu")
    publish(remote, "patchcore", "screw")
    assert hub.pull() == [("patchcore", "screw")]


def test_recover_interrupted_install(remote):
    """Après un arrêt pendant l'installation, l'ancienne version (.<cat>.old) est restaurée ou supprimée."""
    remote, _ = remote
    root = weights.weights_dir() / "patchcore"
    local_meta("patchcore", "screw", "2026-12-01")
    os.replace(weights.model_dir("patchcore", "screw"), root / ".screw.old")  # arrêt entre les renommages
    local_meta("patchcore", "carpet", "2026-12-01")
    shutil.copytree(weights.model_dir("patchcore", "carpet"), root / ".carpet.old")  # arrêt avant le rmtree
    assert weights.categories_with_weights("patchcore") == ["carpet"]   # dossiers cachés ignorés
    hub.pull()                                                          # dépôt vide
    assert weights.categories_with_weights("patchcore") == ["carpet", "screw"]
    assert sorted(p.name for p in root.iterdir()) == ["carpet", "screw"]


class Loader(CategoryDetector):
    """Détecteur qui compte ses chargements ; les poids de screw sont « corrompus »."""

    name, family = "patchcore", "Test"
    seen: list = []
    loads = 0

    def _setup(self):
        """Compte les appels à load()."""
        Loader.loads += 1

    def _load_category(self, category, path):
        """Note la catégorie chargée ; échoue pour screw."""
        if category == "screw":
            raise OSError("poids corrompus")
        Loader.seen.append((category, self.device))
        return path


def test_warmup_loads_each_category_and_reports_failures(monkeypatch, tmp_path):
    """warmup charge le détecteur une fois, prépare chaque catégorie et renvoie les échecs sans lever."""
    import inspector.detectors as det

    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "_FACTORIES", {})
    monkeypatch.setattr(det, "SPECS", [("patchcore", __name__, "Loader")])
    for cat in ("carpet", "screw"):
        weights.write_meta("patchcore", cat, library="t", library_version=None, threshold=0.5, val_metrics={})
    Loader.seen, Loader.loads = [], 0
    failures = hub.warmup()
    assert [c for c, _ in Loader.seen] == ["carpet"]
    assert Loader.loads == 1                                  # un seul chargement par détecteur
    assert len(failures) == 1 and "patchcore/screw" in failures[0] and "corrompus" in failures[0]


def test_prepare_needs_load():
    """prepare() avant load() lève RuntimeError."""
    with pytest.raises(RuntimeError, match="load"):
        Loader().prepare("carpet")


class BadUnload(Loader):
    """Détecteur dont le déchargement échoue."""

    def _release(self):
        """Lève toujours RuntimeError."""
        raise RuntimeError("déchargement raté")


def _broken_factory():
    """Fabrique de détecteur qui échoue à la construction."""
    raise RuntimeError("constructeur cassé")


@pytest.mark.parametrize("spec", [("patchcore", "BadUnload"), ("patchcore", "_broken_factory")])
def test_sync_survives_broken_detector(monkeypatch, tmp_path, spec):
    """Un détecteur qui échoue au déchargement ou à la construction : sync sort en 0, ou en 1 avec --strict."""
    import inspector.detectors as det

    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "_FACTORIES", {})
    monkeypatch.setattr(det, "SPECS", [(spec[0], __name__, spec[1])])
    monkeypatch.setattr(hub, "_list_files", lambda repo, rev: [])
    weights.write_meta("patchcore", "carpet", library="t", library_version=None, threshold=0.5, val_metrics={})
    assert hub.main(["sync"]) == 0
    assert hub.main(["sync", "--strict"]) == 1


# --- publication, sur un faux HfApi ---

class FakeApi:
    """Faux `HfApi` qui note chaque appel dans `calls` ; `has_card` simule une fiche déjà publiée."""

    calls: list = []
    has_card = False

    def __init__(self, token=None):
        """Note le jeton utilisé."""
        FakeApi.calls.append(("init", token))

    def create_repo(self, repo, **kw):
        """Note la création du dépôt."""
        FakeApi.calls.append(("create_repo", repo, kw))

    def file_exists(self, repo, path, **kw):
        """Répond selon `has_card`."""
        return FakeApi.has_card

    def upload_file(self, **kw):
        """Note le fichier publié."""
        FakeApi.calls.append(("upload_file", kw["path_in_repo"]))

    def upload_folder(self, **kw):
        """Note le dossier publié et ses motifs de suppression."""
        FakeApi.calls.append(("upload_folder", kw["folder_path"], kw["path_in_repo"], kw["delete_patterns"]))


@pytest.fixture
def fake_api(monkeypatch, tmp_path):
    """Remplace huggingface_hub par `FakeApi`, avec poids et découpages (carpet, screw) temporaires."""
    import types

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeApi))
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path / "w"))
    monkeypatch.setenv("INSPECTOR_WEIGHTS_REPO", "test/weights")
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    for cat in ("carpet", "screw"):
        (splits_dir / f"{cat}.json").write_text("{}")
    monkeypatch.setenv("INSPECTOR_SPLITS_DIR", str(splits_dir))
    FakeApi.calls, FakeApi.has_card = [], False
    return FakeApi


def test_push_publishes_complete_folders(fake_api):
    """push crée le dépôt, publie la fiche absente puis chaque dossier en entier (anciens fichiers supprimés)."""
    for cat in ("carpet", "screw"):
        weights.write_meta("patchcore", cat, library="t", library_version=None, threshold=0.5, val_metrics={})
    assert hub.push("patchcore", ["carpet", "screw"], token="tok") == [
        "test/weights/patchcore/carpet", "test/weights/patchcore/screw"]
    calls = fake_api.calls
    assert calls[0] == ("init", "tok")
    assert calls[1] == ("create_repo", "test/weights", {"repo_type": "model", "private": False, "exist_ok": True})
    assert calls[2] == ("upload_file", "README.md")                  # fiche absente : publiée
    assert calls[3:] == [
        ("upload_folder", weights.model_dir("patchcore", c), f"patchcore/{c}", ["*"]) for c in ("carpet", "screw")]


def test_push_keeps_existing_card(fake_api):
    """Une fiche déjà publiée n'est pas écrasée."""
    weights.write_meta("patchcore", "carpet", library="t", library_version=None, threshold=0.5, val_metrics={})
    fake_api.has_card = True
    hub.push("patchcore", ["carpet"])
    assert not [c for c in fake_api.calls if c[0] == "upload_file"]


@pytest.mark.parametrize("cats, error", [(["carpet", "screw"], weights.WeightsMissingError),
                                         (["carpet", "screw.old"], ValueError)])
def test_push_checks_everything_before_network(fake_api, cats, error):
    """Poids manquants ou nom de catégorie invalide : erreur avant tout appel au Hub."""
    weights.write_meta("patchcore", "carpet", library="t", library_version=None, threshold=0.5, val_metrics={})
    with pytest.raises(error):
        hub.push("patchcore", cats)
    assert fake_api.calls == []                                       # aucun appel au Hub


def test_push_cli_reports_errors_without_traceback(fake_api, capsys):
    """En ligne de commande, un échec de push sort en 1 avec un message court, sans trace Python."""
    assert hub.main(["push", "--model", "patchcore", "--categories", "carpet"]) == 1
    err = capsys.readouterr().err
    assert "Publication impossible" in err and "Traceback" not in err
