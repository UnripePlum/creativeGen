"""Full-image variants for concealment-style metrics (the partial image is always the lines).

Contract
--------
``full_variants(lines, composite, shadow, contour, style) -> {name: (3, H, W)}`` keyed by
``VARIANTS``: ``composite`` (the saved composite, footprint included), ``shadow_gray`` (lines
darkened by the shadow, no footprint), ``contour`` (lines plus the shadow outline stroke) and
``shadow_black`` (lines with the shadow filled black).
"""
from __future__ import annotations

from typing import Mapping

import torch

from shadowgen.drawing import compose
from shadowgen.drawing.types import KnownStyle

VARIANTS = ("composite", "shadow_gray", "contour", "shadow_black")
BLACK = (0.0, 0.0, 0.0)


def full_variants(
    lines: torch.Tensor,
    composite: torch.Tensor,
    shadow: torch.Tensor,
    contour: torch.Tensor,
    style: KnownStyle,
) -> Mapping[str, torch.Tensor]:
    return {
        "composite": composite,
        "shadow_gray": compose.darken(lines, shadow, style.shadow_gray),
        "contour": compose.overlay_stroke(lines, contour, style.stroke_rgb),
        "shadow_black": compose.paint(lines, shadow, BLACK),
    }
