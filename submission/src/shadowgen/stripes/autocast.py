"""Pick the stroke family and the coloured light for a band picture from the picture itself.

The subject (the middle of the frame) must be drawn without its own colour (a tomato without red, a banana
without yellow), and should end up neutral so that its colour is read from the contrast with the coloured
surround (the cyan-lit tomato idea). The family is the one made for the subject's hue; the light is the
opposite of the subject's colour, just strong enough that the subject itself satisfies the family.

Contract
--------
``AutoCastSpec(centre, floor, amounts, extra, secondary)``: ``centre`` = side share of the middle box taken as
the subject; ``floor`` = lowest value of the light's strong channels; ``amounts`` = (lowest, highest) strength;
``extra`` is added to the strength that just neutralises the subject; ``secondary`` = how strong the subject's
second channel must be, relative to its first, to call the hue a mix (yellow, cyan, magenta).
``subject_hue(colour, secondary) -> str``: "red" ... "magenta".
``auto_cast(rgb, spec) -> (colour (3,) float32, amount, family id)``; rgb is (3, H, W) in [0, 1]. Usable as the
``cast`` of ``stripes.barpairs.pair``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from shadowgen.stripes.wavebands import CHANNELS, FAMILIES, PAIR_NAMES, family_for

SEARCH_STEPS = 101


@dataclass(frozen=True)
class AutoCastSpec:
    centre: float
    floor: float
    amounts: tuple[float, float]
    extra: float
    secondary: float

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "AutoCastSpec":
        return cls(float(m["centre"]), float(m["floor"]), (float(m["amounts"][0]), float(m["amounts"][1])),
                   float(m["extra"]), float(m["secondary"]))


def subject_colour(rgb: np.ndarray, centre: float) -> np.ndarray:
    _, h, w = rgb.shape
    dy, dx = int(h * (1 - centre) / 2), int(w * (1 - centre) / 2)
    return rgb[:, dy:h - dy, dx:w - dx].reshape(3, -1).mean(1)


def subject_hue(colour: np.ndarray, secondary: float) -> str:
    chroma = np.asarray(colour, dtype=np.float64) - float(np.min(colour))
    first, second = np.argsort(chroma)[::-1][:2]
    if chroma[second] > secondary * chroma[first]:
        return PAIR_NAMES[tuple(sorted((int(first), int(second))))]
    return CHANNELS[int(first)]


def _fits(colour: np.ndarray, family: int) -> bool:
    fam = FAMILIES[family]
    a, b = fam.others
    k = colour[fam.channel]
    return k <= min(colour[a], colour[b]) if fam.kind == "absent" else k >= max(colour[a], colour[b])


def auto_cast(rgb: np.ndarray, spec: AutoCastSpec) -> tuple[np.ndarray, float, int]:
    subject = subject_colour(rgb, spec.centre).astype(np.float64)
    family = family_for(subject_hue(subject, spec.secondary))
    fam = FAMILIES[family]
    opposite = 1.0 - subject
    colour = opposite / max(float(opposite.max()), 1e-6)
    if fam.kind == "absent":
        colour = np.maximum(colour, spec.floor)
        colour[fam.channel] = 0.0
    else:
        colour[fam.channel] = 1.0
    lo, hi = spec.amounts
    amount = hi
    for a in np.linspace(lo, hi, SEARCH_STEPS):
        if _fits((1 - a) * subject + a * colour, family):
            amount = float(a)
            break
    return colour.astype(np.float32), float(min(hi, amount + spec.extra)), family
