"""Pick the coloured light for a red-free band picture from the picture itself.

The subject (the middle of the frame) should end up neutral, so that against the coloured surround its own
colour is read from contrast (the cyan-lit tomato idea). The light is the opposite of the subject's colour,
kept inside the colours the bands can show (no red; green and blue at least ``floor``), and just strong enough
that the subject's mean red no longer exceeds its green and blue.

Contract
--------
``AutoCastSpec(centre, floor, amounts, extra)``: ``centre`` = side share of the middle box taken as the subject;
``amounts`` = (lowest, highest) strength; ``extra`` is added to the strength that just neutralises the subject.
``auto_cast(rgb, spec) -> (colour (3,) float32, amount)``; rgb is (3, H, W) in [0, 1]. Usable as the ``cast``
of ``stripes.barpairs.pair``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

SEARCH_STEPS = 101


@dataclass(frozen=True)
class AutoCastSpec:
    centre: float
    floor: float
    amounts: tuple[float, float]
    extra: float

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "AutoCastSpec":
        return cls(float(m["centre"]), float(m["floor"]), (float(m["amounts"][0]), float(m["amounts"][1])),
                   float(m["extra"]))


def subject_colour(rgb: np.ndarray, centre: float) -> np.ndarray:
    _, h, w = rgb.shape
    dy, dx = int(h * (1 - centre) / 2), int(w * (1 - centre) / 2)
    return rgb[:, dy:h - dy, dx:w - dx].reshape(3, -1).mean(1)


def auto_cast(rgb: np.ndarray, spec: AutoCastSpec) -> tuple[np.ndarray, float]:
    subject = subject_colour(rgb, spec.centre).astype(np.float64)
    opposite = 1.0 - subject
    gb = opposite[1:] / max(float(opposite[1:].max()), 1e-6)
    colour = np.array([0.0, max(gb[0], spec.floor), max(gb[1], spec.floor)])
    lo, hi = spec.amounts
    amount = hi
    for a in np.linspace(lo, hi, SEARCH_STEPS):
        lit = (1 - a) * subject + a * colour
        if lit[0] <= lit[1:].min():
            amount = float(a)
            break
    return colour.astype(np.float32), float(min(hi, amount + spec.extra))
