"""Crisp ink: re-render detected ink as uniform black strokes (automatic pipeline step, both arms).

Contract
--------
``crisp_ink(image (3, H, W) in [0, 1], spec) -> bool (H, W)``: hysteresis binarisation of the
luminance (pixels darker than ``weak`` are kept when their connected component contains a
pixel darker than ``strong``), then components smaller than ``min_area_px`` are dropped.
The caller paints the mask in pure black.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from shadowgen.drawing.components import component_areas, label_components
from shadowgen.drawing.ink import luminance


@dataclass(frozen=True)
class CrispInkSpec:
    strong: float       # luminance below this seeds a stroke
    weak: float         # luminance below this may join a seeded stroke (weak > strong)
    min_area_px: int    # specks smaller than this are dropped


def crisp_ink(image: torch.Tensor, spec: CrispInkSpec) -> torch.Tensor:
    lum = luminance(image.float().cpu())[0]
    weak = lum < spec.weak
    labels, n = label_components(weak)
    if n == 0:
        return weak
    seeded = torch.zeros(n + 1, dtype=torch.bool)
    seeded[labels[lum < spec.strong].unique()] = True
    seeded[0] = False
    big = component_areas(labels, n) >= spec.min_area_px
    keep = seeded & big
    keep[0] = False
    return keep[labels]
