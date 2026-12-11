"""Synchronisation des poids avec le Hugging Face Hub, sur un dépôt simulé (aucun accès réseau)."""
import json
import shutil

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
        assert (repo, rev) == ("test/weights", "main")
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    def remote_meta(repo, rev, model, category):
        return (root / model / category / weights.META).read_bytes()

    def download(repo, rev, model, category, dest_root):
        calls.append((model, category))
        shutil.copytree(root / model / category, dest_root / model / category, dirs_exist_ok=True)

    monkeypatch.setattr(hub, "_list_files", list_files)
    monkeypatch.setattr(hub, "_remote_meta", remote_meta)
    monkeypatch.setattr(hub, "_download_folder", download)
    return root, calls


def publish(root, model, category, trained_at="2026-12-01", blob=b"poids"):
    d = root / model / category
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.bin").write_bytes(blob)
    (d / weights.META).write_text(json.dumps({"model": model, "threshold": 0.5, "trained_at": trained_at}))


def test_remote_pairs_need_meta():
    files = ["README.md", "patchcore/screw/meta.json", "patchcore/screw/model.ckpt",
             "yolo11n/carpet/best.pt", ".incoming/x/meta.json", "a/b/c/meta.json"]
    assert hub.remote_pairs(files) == [("patchcore", "screw")]


def test_pull_downloads_missing_then_nothing(remote):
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
    remote, _ = remote
    publish(remote, "patchcore", "screw")
    monkeypatch.setattr(hub, "_download_folder", lambda *a: None)
    with pytest.raises(RuntimeError, match="incomplet"):
        hub.pull()
    assert not weights.has_weights("patchcore", "screw")


def test_sync_survives_unreachable_hub(monkeypatch, tmp_path):
    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path))

    def offline(repo, rev):
        raise OSError("réseau injoignable")

    monkeypatch.setattr(hub, "_list_files", offline)
    monkeypatch.setattr(registry, "_FACTORIES", {})
    assert hub.main(["sync", "--no-warmup"]) == 0
    assert hub.main(["sync", "--no-warmup", "--strict"]) == 1


class Loader(CategoryDetector):
    name, family = "patchcore", "Test"
    seen: list = []

    def _load_category(self, category, path):
        if category == "screw":
            raise OSError("poids corrompus")
        Loader.seen.append((category, self.device))
        return path


def test_warmup_loads_each_category_and_reports_failures(monkeypatch, tmp_path):
    import inspector.detectors as det

    monkeypatch.setenv("INSPECTOR_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "_FACTORIES", {})
    monkeypatch.setattr(det, "SPECS", [("patchcore", __name__, "Loader")])
    for cat in ("carpet", "screw"):
        weights.write_meta("patchcore", cat, library="t", library_version=None, threshold=0.5, val_metrics={})
    Loader.seen = []
    failures = hub.warmup()
    assert [c for c, _ in Loader.seen] == ["carpet"]
    assert len(failures) == 1 and "patchcore/screw" in failures[0] and "corrompus" in failures[0]


def test_prepare_needs_load():
    with pytest.raises(RuntimeError, match="load"):
        Loader().prepare("carpet")
