"""Base images for v2 sampling (SDEdit start and latent-blend target).

Contract
--------
``build_base(spec, zones, palette, object_image=None) -> (3, H, W)`` for ``spec.kind`` in ``KINDS``:
  ``fill``: gray shadow on white paper with the object stand-in;
  ``fill_outline``: the same plus an outline of luminance ``outline_value`` and width
  ``outline_px`` along the cast-shadow boundary (not over the object).
``shadow_edge(zones, width_px) -> (1, H, W)``: a band of total width ``width_px`` centred on the
cast-shadow boundary, outside the object.
"""
from __future__ import annotations

from typing import Callable, Mapping, Optional

import torch

from shadowgen.drawing import compose, masks
from shadowgen.drawing.constrained_types import BaseSpec, PaletteSpec
from shadowgen.drawing.zones import Zones, background


def shadow_edge(zones: Zones, width_px: float) -> torch.Tensor:
    return masks.outline(zones.cast, width_px) * (1 - zones.obj)


def _fill(spec: BaseSpec, z: Zones, p: PaletteSpec, object_image: Optional[torch.Tensor] = None) -> torch.Tensor:
    return background(z, p, object_image)


def _fill_outline(spec: BaseSpec, z: Zones, p: PaletteSpec, object_image: Optional[torch.Tensor] = None) -> torch.Tensor:
    return compose.paint(background(z, p, object_image), shadow_edge(z, spec.outline_px), [spec.outline_value] * 3)


KINDS: Mapping[str, Callable[..., torch.Tensor]] = {
    "fill": _fill,
    "fill_outline": _fill_outline,
}


def build_base(
    spec: BaseSpec, zones: Zones, palette: PaletteSpec, object_image: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if spec.kind not in KINDS:
        raise KeyError(f"unknown base kind {spec.kind!r}; known: {sorted(KINDS)}")
    return KINDS[spec.kind](spec, zones, palette, object_image)
