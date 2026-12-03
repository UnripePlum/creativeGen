"""Red-free colour bands: a picture as vertical strokes of white, cyan, green and blue on black.

The rule is the team's own (teammate's experiment ``contributions/shape-color-baselines/experiments/
45-waveform-color/tomato.py``, function ``encode``), restated here for arrays so it can make training pairs.
Each band shows its own row colour as four side-by-side strokes whose widths add up to that colour, so a
shrunk band has the colour of the picture; no pixel has more red than green or blue.

Contract
--------
``WaveSpec(bands, gain, offset_base, offset_swing, offset_scale)``: ``bands`` across the side; ``gain`` = share
of a band the strokes may fill; the strokes start at ``offset_base + offset_swing * tanh((g - column mean of
g) / offset_scale)`` of the band (the wavy left edge).
``red_free(rgb) -> rgb``: red lowered to min(r, g, b). (3, H, W) in [0, 1].
``wave_bands(rgb, spec) -> (3, H, W) float32``: rgb must be red-free and W a multiple of ``spec.bands``.
The mean over each band's columns equals ``gain`` times the band's mean colour.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

STROKES = np.array([[1, 1, 1], [0, 1, 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64)   # white, cyan, green, blue


@dataclass(frozen=True)
class WaveSpec:
    bands: int
    gain: float
    offset_base: float
    offset_swing: float
    offset_scale: float

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "WaveSpec":
        return cls(int(m["bands"]), float(m["gain"]), float(m["offset_base"]), float(m["offset_swing"]),
                   float(m["offset_scale"]))


def red_free(rgb: np.ndarray) -> np.ndarray:
    out = np.array(rgb, dtype=np.float32)
    out[0] = out.min(0)
    return out


def wave_bands(rgb: np.ndarray, spec: WaveSpec) -> np.ndarray:
    _, h, w = rgb.shape
    sub = w // spec.bands
    if sub * spec.bands != w:
        raise ValueError(f"width {w} is not a multiple of {spec.bands} bands")
    r, g, b = rgb.astype(np.float64).reshape(3, h, spec.bands, sub).mean(3)          # (H, bands) each
    common = np.minimum(g, b)
    widths = spec.gain * np.stack((r, common - r, g - common, b - common), -1)        # (H, bands, 4)
    offsets = spec.offset_base + spec.offset_swing * np.tanh((g - g.mean(0)) / spec.offset_scale)
    ends = offsets[..., None] + np.cumsum(widths, -1)
    starts = ends - widths
    x = np.arange(sub)[None, None, None, :] / sub
    cover = np.maximum(0, np.minimum(x + 1 / sub, ends[..., None]) - np.maximum(x, starts[..., None])) * sub
    out = np.einsum("hbkx,kc->hbxc", cover, STROKES).reshape(h, w, 3)
    return np.clip(out, 0, 1).transpose(2, 0, 1).astype(np.float32)
