"""Bar layout for the reference style: thick white vertical bars on black whose widths carry one face, with an
RGB split (red channel's bars shifted one way, blue the other) so the bar edges get red and blue fringes.
Pure array code; it is only the target SDXL is held to (``stripes.guided``), never the output.

Contract
--------
``BarLayoutSpec(count, min_frac, max_frac, anchor, rgb_split, sampling, smooth)``: ``count`` bars across the side, width range as a
share of the bar period, ``anchor`` as in ``encode.vertical_stripes``, ``rgb_split`` px each of R (right) and
B (left) is shifted; 0 gives a grey layout. ``sampling`` as in ``encode.vertical_stripes``.
``smooth``: Gaussian sigma (px) splitting the face into a smooth base and fine detail; the bar width follows
``base + detail * fine`` (detail 0 = smooth bars only). ``fringe``: red bars widen by
``fringe * |fine|``, so a red fringe appears only where the edge carries fine detail. ``grain``: Gaussian
sigma (px) that removes speckle (hair strands) from the face before anything else.
``bar_layout(face, spec) -> (3, H, W) float32`` in [0, 1]. The channel mean keeps the face in the bar widths.
``colour_bar_layout(face_rgb, spec) -> (3, H, W)``: face_rgb (3, H, W); each colour channel sets its own bar
width (the reference: a colour portrait as RGB line halftone, so skin edges fringe red, a blue tie blue).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from shadowgen.stripes.encode import vertical_stripes
from shadowgen.stripes.solve import views


@dataclass(frozen=True)
class BarLayoutSpec:
    count: int
    min_frac: float
    max_frac: float
    anchor: str = "centre"
    rgb_split: int = 0
    sampling: str = "cell"
    smooth: float = 0.0
    detail: float = 1.0
    fringe: float = 0.0
    grain: float = 0.0

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "BarLayoutSpec":
        return cls(int(m["count"]), float(m["min_frac"]), float(m["max_frac"]), str(m.get("anchor", "centre")),
                   int(m.get("rgb_split", 0)), str(m.get("sampling", "cell")),
                   float(m.get("smooth", 0.0)), float(m.get("detail", 1.0)), float(m.get("fringe", 0.0)),
                   float(m.get("grain", 0.0)))


def bar_layout(face: np.ndarray, spec: BarLayoutSpec) -> np.ndarray:
    n = face.shape[1]
    if spec.grain > 0:
        face = views(face, 1, spec.grain)[2]
    base = views(face, 1, spec.smooth)[2] if spec.smooth > 0 else face
    fine = face - base
    level = base + spec.detail * fine
    edge = spec.fringe * np.abs(fine)
    period = n // spec.count
    chans = [vertical_stripes(np.clip(level + d, 0.0, 1.0), period, spec.min_frac, spec.max_frac, spec.anchor,
                              spec.sampling).astype(np.float32) for d in (edge, 0.0, 0.0)]
    s = spec.rgb_split
    if s:
        chans = [np.roll(chans[0], s, axis=1), chans[1], np.roll(chans[2], -s, axis=1)]
    return np.stack(chans)


def colour_bar_layout(face_rgb: np.ndarray, spec: BarLayoutSpec) -> np.ndarray:
    return np.stack([bar_layout(ch, spec)[1] for ch in face_rgb])
