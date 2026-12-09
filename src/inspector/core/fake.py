"""Détecteurs factices pour développer l'UI sans GPU ni poids (INSPECTOR_FAKE=1).

Score et heatmap sont aléatoires mais reproductibles : même image + même
modèle = même sortie. Aucune de ces valeurs ne reflète une vraie performance.
"""
from __future__ import annotations

import time
import zlib

import numpy as np

from inspector.core.registry import register
from inspector.core.result import Result

_SIZE = 64


class FakeDetector:
    def __init__(self, name: str, family: str, needs_defect_images: bool = False,
                 uses_boxes: bool = False, delay_s: float = 0.4) -> None:
        self.name = name
        self.family = family
        self.needs_defect_images = needs_defect_images
        self.uses_boxes = uses_boxes
        self.delay_s = delay_s
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def predict(self, image: np.ndarray, category: str) -> Result:
        t0 = time.perf_counter()
        seed = zlib.crc32(np.ascontiguousarray(image).tobytes()) ^ zlib.crc32(self.name.encode())
        rng = np.random.default_rng(seed)
        score = float(rng.uniform(0, 1))
        cy, cx = rng.uniform(0.2, 0.8, 2) * _SIZE
        sigma = rng.uniform(4, 9)
        yy, xx = np.mgrid[0:_SIZE, 0:_SIZE]
        heat = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2)) * score
        heat = np.clip(heat + rng.uniform(0, 0.05, heat.shape), 0, 1).astype(np.float32)
        boxes = []
        if self.uses_boxes and score >= 0.5:
            h, w = image.shape[:2]
            r = sigma * 1.5 / _SIZE
            boxes.append(tuple(float(v) for v in ((cx / _SIZE - r) * w, (cy / _SIZE - r) * h,
                          (cx / _SIZE + r) * w, (cy / _SIZE + r) * h, score)))
        time.sleep(self.delay_s)
        return Result(score=score, is_defect=score >= 0.5,
                      heatmap=None if self.uses_boxes else heat, boxes=boxes,
                      latency_ms=(time.perf_counter() - t0) * 1000, model_name=self.name)


def register_fakes() -> None:
    specs = [
        ("fake-statistique", "Statistique", False, False),
        ("fake-banque-memoire", "Banque de mémoire", False, False),
        ("fake-reconstruction", "Reconstruction", False, False),
        ("fake-detection", "Détection supervisée", True, True),
    ]
    for name, family, needs, boxes in specs:
        register(name, lambda n=name, f=family, d=needs, b=boxes: FakeDetector(n, f, d, b))
