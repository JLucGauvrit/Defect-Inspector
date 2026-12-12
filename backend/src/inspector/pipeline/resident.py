"""!Détecteurs gardés chargés entre les requêtes (un seul GPU).

Charger un modèle coûte bien plus cher que prédire (Clipstral sur CPU : environ 160 s pour un cycle
chargement, prédiction, déchargement contre 50 s pour la prédiction seule), et des cycles répétés
font monter la RSS du processus (fragmentation). Un détecteur est donc chargé au premier usage
puis réutilisé.

Politique d'éviction, volontairement simple :

- LRU borné en nombre : au plus `INSPECTOR_MAX_LOADED` détecteurs chargés (4 par défaut, soit tous
  les modèles du projet). L'onglet Comparaison les appelle tour à tour : avec une borne plus petite,
  le LRU les déchargerait tous à chaque comparaison. En prod (RTX 2060 SUPER, 8 Go), les quatre
  tiennent ensemble en VRAM (Clipstral en float16 environ 2,5 Go, les autres moins de 1 Go).
  Mettre 1 ou 2 sur une machine sans GPU et avec peu de RAM.
- VRAM annoncée : avant chaque prédiction, le cache consulte `vram_needed(category)` du détecteur
  (s'il existe, voir `CategoryDetector.vram_needed`). Si la VRAM libre est plus petite, les autres
  détecteurs sont déchargés, du moins récemment utilisé au plus récent, jusqu'à ce qu'elle suffise.
  Sert à Clipstral, qui se replierait sinon sur CPU sans lever d'erreur.
- Mémoire épuisée (`torch.cuda.OutOfMemoryError`, `MemoryError`) au chargement ou à la prédiction :
  tous les détecteurs sont déchargés, y compris celui demandé (ce qui oublie aussi ses autres
  catégories), puis un seul nouvel essai. S'il échoue encore, l'erreur remonte et rien ne reste chargé.
  Le noyau qui tue le conteneur (dépassement de `mem_limit`) n'est pas une exception : il n'est pas
  rattrapable ici.

Une borne en octets demanderait d'estimer la taille de chaque modèle (VRAM et RAM, par catégorie) :
la VRAM annoncée et le nouvel essai sur mémoire épuisée couvrent ces cas sans estimation.

Sûreté vis-à-vis des threads : l'API sérialise déjà les inférences (`_gpu_lock` de
`inspector.api.app`). Le cache prend en plus son propre verrou, tenu pendant toute la prédiction :
aucun détecteur ne peut être déchargé pendant qu'un autre thread s'en sert.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from inspector.core import registry
from inspector.core.registry import Detector
from inspector.core.result import Result
from inspector.detectors.base import free_memory

log = logging.getLogger("inspector")

## Variable d'environnement : nombre maximal de détecteurs gardés chargés.
MAX_LOADED_ENV = "INSPECTOR_MAX_LOADED"
## Borne par défaut : les quatre modèles du projet (voir la politique en tête de module).
DEFAULT_MAX_LOADED = 4


def max_loaded_from_env() -> int:
    """!Borne du cache lue dans `INSPECTOR_MAX_LOADED`, sinon `DEFAULT_MAX_LOADED`.
    @return entier supérieur ou égal à 1.
    @throws ValueError valeur qui n'est pas un entier supérieur ou égal à 1.
    """
    raw = (os.environ.get(MAX_LOADED_ENV) or "").strip()
    if not raw:
        return DEFAULT_MAX_LOADED
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{MAX_LOADED_ENV}={raw!r} : attendu un entier supérieur ou égal à 1")
    return value


def is_out_of_memory(exc: BaseException) -> bool:
    """!Dit si une exception signale une mémoire épuisée (GPU ou RAM).

    Reconnaît `MemoryError`, `torch.cuda.OutOfMemoryError` (si torch est importé) et les
    `RuntimeError` dont le message contient « out of memory » (anciennes versions de torch,
    erreurs CUDA enveloppées par une bibliothèque).
    @param exc exception levée par un détecteur.
    @return True pour une mémoire épuisée.
    """
    if isinstance(exc, MemoryError):
        return True
    torch = sys.modules.get("torch")
    oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if isinstance(oom, type) and isinstance(exc, oom):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def free_vram() -> int | None:
    """!VRAM libre du GPU courant (`torch.cuda.mem_get_info`), sans importer torch.
    @return octets libres, None sans torch importé ou sans GPU utilisable.
    """
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return int(torch.cuda.mem_get_info()[0])


class DetectorCache:
    """!Détecteurs chargés, du moins récemment utilisé au plus récent, bornés en nombre.

    Chaque entrée retient la fabrique du registre qui a créé le détecteur : si `register` la
    remplace, l'ancien détecteur est déchargé au prochain accès au cache.
    """

    def __init__(self, max_loaded: int | None = None) -> None:
        """!
        @param max_loaded nombre maximal de détecteurs chargés ; None pour `max_loaded_from_env()`.
        @throws ValueError borne inférieure à 1.
        """
        limit = max_loaded_from_env() if max_loaded is None else int(max_loaded)
        if limit < 1:
            raise ValueError(f"max_loaded doit valoir au moins 1 (reçu {limit})")
        ## Nombre maximal de détecteurs chargés en même temps.
        self.max_loaded = limit
        ## Nom vers (fabrique du registre, détecteur chargé), du moins récent au plus récent.
        self._loaded: OrderedDict[str, tuple[Any, Detector]] = OrderedDict()
        ## Verrou réentrant : tenu pendant chargement, prédiction et éviction.
        self._lock = threading.RLock()

    def names(self) -> list[str]:
        """!@return les noms des détecteurs chargés, du moins récemment utilisé au plus récent."""
        with self._lock:
            return list(self._loaded)

    def predict(self, name: str, image: np.ndarray, category: str) -> Result:
        """!Prédit avec le détecteur `name`, chargé au premier usage puis gardé.

        Sur mémoire épuisée, décharge tous les détecteurs et refait un seul essai. Toute autre erreur
        de `predict` remonte telle quelle et le détecteur reste chargé : `CategoryDetector` n'enregistre
        un état qu'une fois chargé en entier, une erreur ne le laisse pas à moitié rempli.
        @param name nom du modèle dans le registre.
        @param image image HxWx3 uint8 (RGB).
        @param category catégorie MVTec.
        @return le `Result` du détecteur.
        @throws KeyError modèle absent du registre.
        @throws MemoryError mémoire encore épuisée après déchargement de tous les détecteurs
                (ou `torch.cuda.OutOfMemoryError`).
        """
        with self._lock:
            try:
                return self._ready(name, category).predict(image, category)
            except Exception as exc:
                if not is_out_of_memory(exc):
                    raise
            # Hors du bloc except : la trace et les tenseurs qu'elle retient sont libérés avant le nouvel essai.
            log.warning("%s : mémoire épuisée, déchargement de %s puis nouvel essai", name, self.names())
            self.clear()
            try:
                return self._ready(name, category).predict(image, category)
            except Exception as exc:
                if is_out_of_memory(exc):
                    log.error("%s : mémoire épuisée même seul en mémoire", name)
                    self.evict(name)
                raise

    def evict(self, name: str) -> bool:
        """!Décharge un détecteur et rend sa mémoire (`unload`, puis `free_memory`).

        Une erreur de `unload` est journalisée sans remonter : le détecteur est oublié quand même.
        @param name nom du modèle.
        @return True si le détecteur était chargé.
        """
        with self._lock:
            entry = self._loaded.pop(name, None)
            if entry is None:
                return False
            det = entry[1]
            del entry
            log.info("%s : déchargement", name)
            try:
                det.unload()
            except Exception:
                log.exception("%s : échec du déchargement", name)
            del det  # dernière référence tenue par le cache, avant le ramasse-miettes
            free_memory()
            return True

    def clear(self) -> None:
        """!Décharge tous les détecteurs, du moins récemment utilisé au plus récent (arrêt de l'API)."""
        with self._lock:
            for name in list(self._loaded):
                self.evict(name)

    def _prune(self) -> None:
        """Décharge les détecteurs dont la fabrique n'est plus celle du registre (retirés ou remplacés)."""
        # Le registre (contrat figé de inspector.core) n'expose pas ses fabriques : lecture seule de _FACTORIES.
        for name, (factory, _) in list(self._loaded.items()):
            if registry._FACTORIES.get(name) is not factory:
                self.evict(name)

    def _ready(self, name: str, category: str) -> Detector:
        """!Détecteur chargé, avec assez de VRAM libre pour ce qu'il annonce (`vram_needed`).

        Tant que la VRAM libre est plus petite que l'annonce, le moins récemment utilisé des autres
        détecteurs est déchargé. S'il n'en reste plus, le détecteur décide seul (repli CPU de Clipstral).
        @param name nom du modèle.
        @param category catégorie MVTec de la prédiction à venir.
        @return détecteur prêt à prédire.
        @throws KeyError modèle absent du registre.
        """
        det = self._acquire(name)
        needed = getattr(det, "vram_needed", None)
        need = int(needed(category)) if callable(needed) else 0
        while need > 0:
            free = free_vram()
            others = [n for n in self._loaded if n != name]
            if free is None or free >= need or not others:
                break
            log.info("%s : %.2f Go de VRAM requis, %.2f Go libres, déchargement de %s",
                     name, need / 1024**3, free / 1024**3, others[0])
            self.evict(others[0])
        return det

    def _acquire(self, name: str) -> Detector:
        """!Renvoie le détecteur chargé, en le créant et le chargeant au premier usage.
        @param name nom du modèle.
        @return détecteur prêt à prédire, marqué comme le plus récemment utilisé.
        @throws KeyError modèle absent du registre.
        """
        self._prune()
        if name in self._loaded:
            self._loaded.move_to_end(name)
            return self._loaded[name][1]
        factory = registry._FACTORIES.get(name)
        det = registry.get(name)
        while len(self._loaded) >= self.max_loaded:  # place libérée avant de charger le nouveau
            self.evict(next(iter(self._loaded)))
        log.info("%s : chargement", name)
        try:
            det.load()
        except BaseException:
            try:
                det.unload()  # état partiel
            except Exception:
                log.exception("%s : échec du déchargement après un chargement raté", name)
            raise
        self._loaded[name] = (factory, det)
        return det


## Cache du processus, utilisé par `inspector.pipeline.graph.infer` et vidé à l'arrêt de l'API.
CACHE = DetectorCache()
