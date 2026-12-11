"""!Poids entraînés sur le Hugging Face Hub : publication et synchronisation de la prod.

Le dépôt de modèles (`INSPECTOR_WEIGHTS_REPO`, public) reproduit l'arborescence locale :

    <modèle>/<catégorie>/meta.json   (+ fichiers de poids propres au modèle)

- `push` (machine d'entraînement, `HF_TOKEN` en écriture) publie les dossiers complets ;
- `pull` (service `weights-sync` de la prod, sans jeton) télécharge un dossier quand son
  `meta.json` distant diffère du local ou que le local manque. Un dossier est d'abord téléchargé
  à part puis mis en place d'un seul renommage : un arrêt brutal ne laisse pas de poids partiels.
  Les poids locaux absents du dépôt (entraînés sur place) ne sont jamais supprimés ;
- `warmup` charge chaque détecteur enregistré pour chaque catégorie, ce qui télécharge dans
  `HF_HOME` / `TORCH_HOME` les modèles pré-entraînés dont il dépend (backbones, modèle Mistral) et
  vérifie que les poids se chargent, avant que l'api ne démarre.

Lancement : `python -m inspector.hub sync` (prod), `python -m inspector.hub push --model ...`.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys
from pathlib import Path

from inspector import weights

log = logging.getLogger("inspector")

## Dépôt Hugging Face des poids, si INSPECTOR_WEIGHTS_REPO n'est pas défini.
DEFAULT_REPO = "Jihlrook/defect-inspector-weights"
## Dossier de téléchargement temporaire, sous INSPECTOR_WEIGHTS_DIR (même volume : renommage atomique).
INCOMING = ".incoming"

_META_PATH = re.compile(rf"^([^/.][^/]*)/([^/.][^/]*)/{re.escape(weights.META)}$")

## Fiche du dépôt, publiée par `push` si le dépôt n'en a pas.
MODEL_CARD = """---
license: other
license_name: cc-by-nc-sa-4.0-and-agpl-3.0
tags: [anomaly-detection, mvtec-ad, defect-inspector]
---
# Defect Inspector : poids entraînés

Poids des détecteurs de [Defect Inspector](https://github.com/JLucGauvrit/Defect-Inspector),
entraînés sur [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).
Un dossier par modèle et par catégorie : `<modèle>/<catégorie>/`, avec un `meta.json`
(version de la bibliothèque, date, seuil calibré sur val, métriques val).

## Licences

- Tous les poids sont dérivés de MVTec AD, sous licence
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) : **usage non commercial
  uniquement**, partage dans les mêmes conditions.
- `yolo11n/` : modèles Ultralytics, en plus sous licence
  [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
- `patchcore/`, `efficientad/` : entraînés avec Anomalib (Apache 2.0).

MVTec AD : Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger, « A Comprehensive
Real-World Dataset for Unsupervised Anomaly Detection », CVPR 2019. © 2019 MVTec Software GmbH.
"""


def repo_id() -> str:
    """!Dépôt des poids : `INSPECTOR_WEIGHTS_REPO`, sinon `DEFAULT_REPO`."""
    return os.environ.get("INSPECTOR_WEIGHTS_REPO") or DEFAULT_REPO


def revision() -> str:
    """!Révision du dépôt (branche, tag ou commit) : `INSPECTOR_WEIGHTS_REVISION`, sinon main."""
    return os.environ.get("INSPECTOR_WEIGHTS_REVISION") or "main"


# --- accès au Hub, isolés pour les tests ---

def _list_files(repo: str, rev: str) -> list[str]:
    from huggingface_hub import HfApi

    return HfApi().list_repo_files(repo, repo_type="model", revision=rev)


def _remote_meta(repo: str, rev: str, model: str, category: str) -> bytes:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, f"{model}/{category}/{weights.META}", repo_type="model",
                                revision=rev)).read_bytes()


def _download_folder(repo: str, rev: str, model: str, category: str, dest_root: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type="model", revision=rev, local_dir=dest_root,
                      allow_patterns=[f"{model}/{category}/*"])


# --- synchronisation ---

def remote_pairs(files: list[str]) -> list[tuple[str, str]]:
    """!Couples (modèle, catégorie) complets d'un dépôt : ceux qui ont un meta.json.
    @param files chemins des fichiers du dépôt.
    """
    return sorted({m.groups() for f in files if (m := _META_PATH.match(f))})


def _install(staged: Path, dest: Path) -> None:
    """Remplace dest par staged (deux renommages ; l'ancien dossier est supprimé ensuite)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    old = dest.with_name(dest.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if dest.exists():
        os.replace(dest, old)
    os.replace(staged, dest)
    shutil.rmtree(old, ignore_errors=True)


def pull(models: list[str] | None = None) -> list[tuple[str, str]]:
    """!Télécharge les poids du dépôt absents ou différents en local.

    @param models modèles à synchroniser ; tous ceux du dépôt si None.
    @return couples (modèle, catégorie) téléchargés.
    @throws Exception erreur réseau ou dépôt introuvable (à traiter par l'appelant).
    """
    repo, rev = repo_id(), revision()
    pairs = [p for p in remote_pairs(_list_files(repo, rev)) if models is None or p[0] in models]
    staging = weights.weights_dir() / INCOMING
    done = []
    for model, category in pairs:
        local_meta = weights.model_dir(model, category) / weights.META
        remote = _remote_meta(repo, rev, model, category)
        if local_meta.is_file() and local_meta.read_bytes() == remote:
            log.info("%s/%s : à jour", model, category)
            continue
        log.info("%s/%s : téléchargement depuis %s@%s", model, category, repo, rev)
        shutil.rmtree(staging, ignore_errors=True)
        _download_folder(repo, rev, model, category, staging)
        staged = staging / model / category
        if not (staged / weights.META).is_file():
            raise RuntimeError(f"{model}/{category} : téléchargement incomplet (meta.json absent)")
        _install(staged, weights.model_dir(model, category))
        done.append((model, category))
    shutil.rmtree(staging, ignore_errors=True)
    return done


def warmup() -> list[str]:
    """!Charge chaque détecteur enregistré pour chaque catégorie qu'il sert, puis le décharge.

    Télécharge ainsi les modèles pré-entraînés manquants et vérifie que les poids se chargent.
    @return messages d'échec (vide si tout s'est chargé).
    """
    from inspector.core.registry import get
    from inspector.data import splits
    from inspector.detectors import register_available
    from inspector.detectors.base import CategoryDetector

    failures = []
    for name in register_available():
        det = get(name)
        if not isinstance(det, CategoryDetector):
            continue
        cats = weights.categories_with_weights(name)
        if name in weights.WEIGHTS_OPTIONAL:
            cats = splits.split_categories()
        for category in cats:
            try:
                det.load()
                det.prepare(category)
                log.info("%s/%s : prêt", name, category)
            except Exception as exc:  # un modèle cassé ne bloque pas les autres
                log.exception("%s/%s : échec du chargement", name, category)
                failures.append(f"{name}/{category} : {exc}")
            finally:
                det.unload()
    return failures


def push(model: str, categories: list[str], token: str | None = None) -> list[str]:
    """!Publie des dossiers de poids complets sur le dépôt (créé public s'il n'existe pas).
    @param token jeton Hugging Face en écriture ; `HF_TOKEN` si None.
    @return chemins publiés dans le dépôt.
    @throws WeightsMissingError dossier sans meta.json (entraînement inachevé).
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    repo = repo_id()
    for c in categories:
        weights.require(model, c)
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    if not api.file_exists(repo, "README.md", repo_type="model"):
        api.upload_file(path_or_fileobj=MODEL_CARD.encode("utf-8"), path_in_repo="README.md",
                        repo_id=repo, repo_type="model", commit_message="Fiche du dépôt")
    out = []
    for c in categories:
        meta = weights.read_meta(model, c)
        api.upload_folder(folder_path=weights.model_dir(model, c), path_in_repo=f"{model}/{c}",
                          repo_id=repo, repo_type="model", delete_patterns=["*"],
                          commit_message=f"{model}/{c} : entraîné le {meta.get('trained_at')}")
        out.append(f"{repo}/{model}/{c}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m inspector.hub", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync", help="télécharge les poids manquants puis préchauffe les détecteurs")
    s.add_argument("--no-warmup", action="store_true", help="sans préchauffage")
    s.add_argument("--strict", action="store_true",
                   help="code de sortie 1 si le dépôt est injoignable ou si un détecteur ne se charge pas")
    s = sub.add_parser("push", help="publie des poids entraînés (HF_TOKEN en écriture)")
    s.add_argument("--model", required=True)
    s.add_argument("--categories", nargs="+", required=True)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "push":
        cats = [c for v in args.categories for c in v.split(",") if c]
        for path in push(args.model, cats):
            print(f"publié : https://huggingface.co/{path}")
        return 0

    ok = True
    try:
        got = pull()
        log.info("%d dossier(s) de poids téléchargé(s) depuis %s", len(got), repo_id())
    except Exception as exc:  # Hub injoignable : on démarre avec les poids locaux
        ok = False
        log.warning("Synchronisation impossible avec %s (%s) : poids locaux conservés.",
                    repo_id(), str(exc).splitlines()[0] if str(exc) else type(exc).__name__)
    if not args.no_warmup:
        failures = warmup()
        for f in failures:
            log.error("Préchauffage : %s", f)
        ok = ok and not failures
    from inspector.detectors import SPECS

    present = {name: weights.categories_with_weights(name) for name, _, _ in SPECS}
    log.info("Poids présents : %s", present)
    return 1 if args.strict and not ok else 0


if __name__ == "__main__":
    sys.exit(main())
