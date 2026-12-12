"""!Poids entraînés sur le Hugging Face Hub : publication et synchronisation de la prod.

Le dépôt de modèles (`INSPECTOR_WEIGHTS_REPO`, public) reproduit l'arborescence locale :

```
<modèle>/<catégorie>/meta.json   (+ fichiers de poids propres au modèle)
```

- `push` (machine d'entraînement, `HF_TOKEN` en écriture) publie les dossiers complets ;
- `pull` (service `weights-sync` de la prod, sans jeton) télécharge un dossier quand le local
  manque, ou quand le `meta.json` publié diffère du local avec un `trained_at` plus récent : des
  poids entraînés sur place après la dernière publication sont gardés. Un dossier est d'abord
  téléchargé à part puis mis en place par renommage : un arrêt brutal ne laisse pas de poids
  partiels (`recover` répare un remplacement interrompu). Les poids locaux absents du dépôt ne
  sont jamais supprimés ;
- `warmup` charge chaque détecteur enregistré et prépare chaque catégorie, ce qui télécharge dans
  `HF_HOME` / `TORCH_HOME` les modèles pré-entraînés dont il dépend (backbones, modèle Mistral) et
  vérifie que les poids se chargent, avant que l'api ne démarre.

Lancement : `python -m inspector.hub sync` (prod), `python -m inspector.hub push --model ...`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from inspector import weights

log = logging.getLogger("inspector")

## Dépôt Hugging Face des poids, si INSPECTOR_WEIGHTS_REPO n'est pas défini.
DEFAULT_REPO = "Jihlrook/defect-inspector-weights"
## Dossier de téléchargement temporaire, sous INSPECTOR_WEIGHTS_DIR (même volume : renommage atomique).
INCOMING = ".incoming"

## Chemin d'un meta.json publié : `<modèle>/<catégorie>/meta.json` (dossiers cachés exclus).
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
    """!@return la liste des fichiers du dépôt de modèles `repo` à la révision `rev`."""
    from huggingface_hub import HfApi

    return HfApi().list_repo_files(repo, repo_type="model", revision=rev)


def _remote_meta(repo: str, rev: str, model: str, category: str) -> bytes:
    """!Télécharge le meta.json publié d'un modèle et d'une catégorie.
    @param repo dépôt Hugging Face.
    @param rev révision (branche, tag ou commit).
    @param model nom du modèle.
    @param category catégorie MVTec.
    @return contenu brut du fichier.
    """
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, f"{model}/{category}/{weights.META}", repo_type="model",
                                revision=rev)).read_bytes()


def _download_folder(repo: str, rev: str, model: str, category: str, dest_root: Path) -> None:
    """!Télécharge le dossier `<modèle>/<catégorie>` du dépôt sous `dest_root`.
    @param repo dépôt Hugging Face.
    @param rev révision (branche, tag ou commit).
    @param model nom du modèle.
    @param category catégorie MVTec.
    @param dest_root dossier de destination (la structure `<modèle>/<catégorie>` y est recréée).
    """
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type="model", revision=rev, local_dir=dest_root,
                      allow_patterns=[f"{model}/{category}/*"])


# --- synchronisation ---

def remote_pairs(files: list[str]) -> list[tuple[str, str]]:
    """!Couples (modèle, catégorie) complets d'un dépôt : ceux qui ont un meta.json.
    @param files chemins des fichiers du dépôt.
    @return couples (modèle, catégorie) triés, sans nom caché (commençant par un point).
    """
    return sorted({m.groups() for f in files if (m := _META_PATH.match(f))})


def _old(dest: Path) -> Path:
    """Dossier caché où l'ancienne version de dest attend pendant le remplacement."""
    return dest.with_name(f".{dest.name}.old")


def _install(staged: Path, dest: Path) -> None:
    """Remplace dest par staged (deux renommages ; l'ancien dossier est supprimé ensuite)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    old = _old(dest)
    shutil.rmtree(old, ignore_errors=True)
    if dest.exists():
        os.replace(dest, old)
    os.replace(staged, dest)
    shutil.rmtree(old, ignore_errors=True)


def recover() -> None:
    """!Répare un remplacement interrompu par un arrêt brutal.

    Un dossier `.<cat>.old` sans `<cat>` reprend sa place ; à côté d'un `<cat>` complet, il est supprimé.
    """
    root = weights.weights_dir()
    if not root.is_dir():
        return
    for old in root.glob("*/.*.old"):
        dest = old.with_name(old.name[1:-len(".old")])
        if (dest / weights.META).is_file():
            shutil.rmtree(old, ignore_errors=True)
        else:
            shutil.rmtree(dest, ignore_errors=True)
            os.replace(old, dest)
            log.warning("%s/%s : remplacement interrompu, ancienne version restaurée", dest.parent.name, dest.name)


def _trained_at(raw: bytes) -> datetime | None:
    """Date d'entraînement d'un meta.json (UTC si sans fuseau), None si absente ou illisible."""
    try:
        value = datetime.fromisoformat(json.loads(raw)["trained_at"])
    except (ValueError, TypeError, KeyError):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def pull(models: list[str] | None = None) -> list[tuple[str, str]]:
    """!Télécharge les poids du dépôt absents en local, ou plus récents que les poids locaux.

    Des poids locaux plus récents que ceux publiés (entraînés sur place sans `push`) sont gardés.
    @param models modèles à synchroniser ; tous ceux du dépôt si None.
    @return couples (modèle, catégorie) téléchargés.
    @throws Exception erreur réseau ou dépôt introuvable (à traiter par l'appelant).
    """
    recover()
    repo, rev = repo_id(), revision()
    pairs = [p for p in remote_pairs(_list_files(repo, rev)) if models is None or p[0] in models]
    staging = weights.weights_dir() / INCOMING
    done = []
    for model, category in pairs:
        local_meta = weights.model_dir(model, category) / weights.META
        remote = _remote_meta(repo, rev, model, category)
        if local_meta.is_file():
            local = local_meta.read_bytes()
            if local == remote:
                log.info("%s/%s : à jour", model, category)
                continue
            mine, theirs = _trained_at(local), _trained_at(remote)
            if mine is not None and (theirs is None or mine >= theirs):
                log.warning("%s/%s : poids locaux (%s) plus récents que ceux publiés (%s), conservés. "
                            "Pour les publier : make publish-weights.", model, category,
                            mine.isoformat(), theirs.isoformat() if theirs else "date inconnue")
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


def _warm(det, name: str, cats: list[str], failures: list[str]) -> None:
    """Charge det une fois, prépare chaque catégorie, puis le décharge ; les échecs vont dans failures."""
    try:
        det.load()
    except Exception as exc:
        log.exception("%s : échec du chargement", name)
        failures.append(f"{name} : {exc}")
        cats = []
    for category in cats:
        try:
            det.prepare(category)
            log.info("%s/%s : prêt", name, category)
        except Exception as exc:  # une catégorie cassée ne bloque pas les autres
            log.exception("%s/%s : échec du chargement", name, category)
            failures.append(f"{name}/{category} : {exc}")
    try:
        det.unload()
    except Exception as exc:
        log.exception("%s : échec du déchargement", name)
        failures.append(f"{name} (déchargement) : {exc}")


def warmup() -> list[str]:
    """!Charge chaque détecteur enregistré une fois, prépare chaque catégorie qu'il sert, puis le décharge.

    Télécharge ainsi les modèles pré-entraînés manquants et vérifie que les poids se chargent.
    Un détecteur sans poids obligatoires (`weights.WEIGHTS_OPTIONAL`) et pas encore calibré n'est
    préparé que pour une catégorie : son modèle est le même pour toutes.
    Aucune erreur d'un détecteur ne sort d'ici : elle est journalisée et rendue dans la liste.
    @return messages d'échec (vide si tout s'est chargé).
    """
    from inspector.core.registry import get
    from inspector.data import splits
    from inspector.detectors import register_available
    from inspector.detectors.base import CategoryDetector

    failures: list[str] = []
    for name in register_available():
        try:
            det = get(name)
        except Exception as exc:
            log.exception("%s : construction impossible", name)
            failures.append(f"{name} : {exc}")
            continue
        if not isinstance(det, CategoryDetector):
            continue
        cats = weights.categories_with_weights(name)
        if not cats and name in weights.WEIGHTS_OPTIONAL:
            cats = splits.split_categories()[:1]
        _warm(det, name, cats, failures)
    return failures


def push(model: str, categories: list[str], token: str | None = None) -> list[str]:
    """!Publie des dossiers de poids complets sur le dépôt (créé public s'il n'existe pas).
    @param model nom du modèle.
    @param categories catégories à publier ; toutes sont vérifiées avant le premier envoi.
    @param token jeton Hugging Face en écriture ; `HF_TOKEN` si None.
    @return chemins publiés dans le dépôt.
    @throws ValueError catégorie sans découpage (nom invalide).
    @throws WeightsMissingError dossier sans meta.json (entraînement inachevé).
    """
    from inspector.data import splits

    known = splits.split_categories()
    for c in categories:
        if c not in known:
            raise ValueError(f"Catégorie inconnue : {c!r} (disponibles : {', '.join(known) or 'aucune'})")
        weights.require(model, c)
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    repo = repo_id()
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
    """!Ligne de commande : `sync [--no-warmup] [--strict]` ou `push --model M --categories C...`.
    @return code de sortie : 0, ou 1 si `push` échoue ou si `sync --strict` rencontre une erreur.
    """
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
        try:
            published = push(args.model, cats)
        except Exception as exc:  # poids absents, jeton refusé, réseau : message court, pas de trace
            msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            print(f"Publication impossible : {msg}", file=sys.stderr)
            return 1
        for path in published:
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
