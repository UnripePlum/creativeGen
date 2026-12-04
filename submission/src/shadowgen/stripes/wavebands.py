"""Colour bands that never show the subject's own colour: a picture as vertical strokes on black.

The rule for a red subject is the team's own (teammate's experiment ``contributions/shape-color-baselines/
experiments/45-waveform-color/tomato.py``, function ``encode``: strokes white, cyan, green, blue; no pixel has
more red than green or blue), restated here for arrays. It is extended to six families, one per subject hue, so
a tomato is drawn without red and a banana without yellow (user 2026-12-04). Each band shows its own row
colour as four side-by-side strokes whose widths add up to that colour, so a shrunk band has the colour of the
(constrained) picture.

Contract
--------
``Family(kind, channel)``: ``kind`` "absent" = channel is never above the other two (subject hue = that
primary); "dominant" = channel is never below the other two (subject hue = the secondary colour made of the
other two, e.g. dominant blue forbids yellow). ``FAMILIES``: the six, index = family id; ``RED_FREE`` = 0.
``family.subject`` / ``family.colours``: the subject hue it is for and its stroke colours, as words.
``family_for(subject_hue) -> family id`` for "red", "yellow", "green", "cyan", "blue", "magenta".
``constrain(rgb, family, pure=False) -> rgb``: the picture pushed into the family. (3, H, W) in [0, 1].
``pure`` (also ``WaveSpec.pure``) keeps only white and the one colour opposite the subject (a tomato in white
and cyan, a banana in white and blue): the family's other two channels are made equal first.
``violations(rgb, family, margin) -> float``: share of pixels outside the family by more than ``margin``.
``WaveSpec(bands, gain, offset_base, offset_swing, offset_scale)``: ``bands`` across the side; ``gain`` = share
of a band the strokes may fill; the strokes start at ``offset_base + offset_swing * tanh((v - column mean of
v) / offset_scale)`` of the band (the wavy left edge), v = the band's guiding channel.
``wave_bands(rgb, spec, family=RED_FREE) -> (3, H, W) float32``: rgb must already be constrained and W a
multiple of ``spec.bands``. The mean over each band's columns equals ``gain`` times the band's mean colour.
``red_free(rgb)`` = ``constrain(rgb, RED_FREE)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

CHANNELS = ("red", "green", "blue")
PAIR_NAMES = {(0, 1): "yellow", (0, 2): "magenta", (1, 2): "cyan"}


@dataclass(frozen=True)
class Family:
    kind: str       # "absent" | "dominant"
    channel: int

    @property
    def others(self) -> tuple[int, int]:
        a, b = [c for c in range(3) if c != self.channel]
        return a, b

    @property
    def subject(self) -> str:
        return CHANNELS[self.channel] if self.kind == "absent" else PAIR_NAMES[self.others]

    @property
    def colours(self) -> str:
        a, b = self.others
        if self.kind == "absent":
            names = (PAIR_NAMES[(a, b)], CHANNELS[a], CHANNELS[b])
        else:
            names = (PAIR_NAMES[tuple(sorted((a, self.channel)))], PAIR_NAMES[tuple(sorted((b, self.channel)))],
                     CHANNELS[self.channel])
        return f"white, {names[0]}, {names[1]} and {names[2]}"

    def palette(self) -> np.ndarray:
        """(4, 3) stroke colours in the order of ``_widths``."""
        a, b = self.others
        rows = np.zeros((4, 3))
        rows[0] = 1
        if self.kind == "absent":
            rows[1, [a, b]] = 1; rows[2, a] = 1; rows[3, b] = 1
        else:
            rows[1, [a, self.channel]] = 1; rows[2, [b, self.channel]] = 1; rows[3, self.channel] = 1
        return rows


FAMILIES = tuple(Family(kind, c) for kind in ("absent", "dominant") for c in range(3))
RED_FREE = 0


def family_for(subject_hue: str) -> int:
    return next(i for i, f in enumerate(FAMILIES) if f.subject == subject_hue)


@dataclass(frozen=True)
class WaveSpec:
    bands: int
    gain: float
    offset_base: float
    offset_swing: float
    offset_scale: float
    pure: bool = False

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "WaveSpec":
        return cls(int(m["bands"]), float(m["gain"]), float(m["offset_base"]), float(m["offset_swing"]),
                   float(m["offset_scale"]), bool(m.get("pure", False)))


def constrain(rgb: np.ndarray, family: int, pure: bool = False) -> np.ndarray:
    fam = FAMILIES[family]
    out = np.array(rgb, dtype=np.float32)
    if pure:                                   # the other two channels made equal: white + the one opposite colour
        a, b = fam.others
        out[a] = out[b] = (out[a] + out[b]) / 2
    out[fam.channel] = out.min(0) if fam.kind == "absent" else out.max(0)
    return out


def violation_map(rgb: np.ndarray, family: int, margin: float = 0.0) -> np.ndarray:
    """(H, W) bool: pixels of ``rgb`` (3, H, W) that show the family's subject colour by more than ``margin``.

    On a plain photo this is where the subject's colour is (the subject region); on a drawn picture it is where
    the picture breaks its family.
    """
    fam = FAMILIES[family]
    a, b = fam.others
    k = rgb[fam.channel]
    if fam.kind == "absent":
        return k > np.minimum(rgb[a], rgb[b]) + margin
    return k < np.maximum(rgb[a], rgb[b]) - margin


def violations(rgb: np.ndarray, family: int, margin: float = 0.0, where: np.ndarray | None = None) -> float:
    """Share of pixels outside the family; ``where`` (H, W bool) limits the count to a region (empty region = 0)."""
    bad = violation_map(rgb, family, margin)
    if where is None:
        return float(bad.mean())
    return float(bad[where].mean()) if where.any() else 0.0


def red_free(rgb: np.ndarray) -> np.ndarray:
    return constrain(rgb, RED_FREE)


def _widths(k: np.ndarray, a: np.ndarray, b: np.ndarray, kind: str) -> np.ndarray:
    if kind == "absent":                       # white, a+b, a, b
        common = np.minimum(a, b)
        return np.stack((k, common - k, a - common, b - common), -1)
    low = np.minimum(a, b)                     # white, a+k, b+k, k
    return np.stack((low, a - low, b - low, k - np.maximum(a, b)), -1)


def wave_bands(rgb: np.ndarray, spec: WaveSpec, family: int = RED_FREE) -> np.ndarray:
    _, h, w = rgb.shape
    sub = w // spec.bands
    if sub * spec.bands != w:
        raise ValueError(f"width {w} is not a multiple of {spec.bands} bands")
    fam = FAMILIES[family]
    x3 = rgb.astype(np.float64).reshape(3, h, spec.bands, sub).mean(3)                 # (3, H, bands)
    k, a, b = x3[fam.channel], x3[fam.others[0]], x3[fam.others[1]]
    widths = spec.gain * np.maximum(_widths(k, a, b, fam.kind), 0)                     # (H, bands, 4)
    guide = a if fam.kind == "absent" else k                                           # the teammate's rule uses green
    offsets = spec.offset_base + spec.offset_swing * np.tanh((guide - guide.mean(0)) / spec.offset_scale)
    ends = offsets[..., None] + np.cumsum(widths, -1)
    starts = ends - widths
    x = np.arange(sub)[None, None, None, :] / sub
    cover = np.maximum(0, np.minimum(x + 1 / sub, ends[..., None]) - np.maximum(x, starts[..., None])) * sub
    out = np.einsum("hbkx,kc->hbxc", cover, fam.palette()).reshape(h, w, 3).transpose(2, 0, 1)
    return np.clip(out, 0, 1).astype(np.float32)
