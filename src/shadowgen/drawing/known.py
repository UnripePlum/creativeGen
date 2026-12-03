"""Known canvases: what the sampler keeps fixed, per conditioning kind.

Contract
--------
``build_known(kind, layers, style) -> KnownCanvas`` for ``kind`` in ``KINDS``:
  - ``blob``: gray shadow fill plus footprint on white; blend over shadow and footprint.
  - ``contour``: the outline of (shadow | footprint) as a stroke on white, footprint painted on
    top; blend only a band around the stroke, plus the footprint.
``erase_mask`` is what gets wiped from the decoded image to produce ``lines``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import torch

from shadowgen.drawing import compose, masks
from shadowgen.drawing.types import KnownStyle
from shadowgen.scene.types import ShadowLayers


@dataclass(frozen=True)
class KnownCanvas:
    image: torch.Tensor       # (3, H, W)
    blend_mask: torch.Tensor  # (1, H, W) pixel region held to ``image`` during sampling
    erase_mask: torch.Tensor  # (1, H, W) region wiped from the decoded drawing
    contour: torch.Tensor     # (1, H, W) shadow outline stroke


def _contour(layers: ShadowLayers, style: KnownStyle) -> torch.Tensor:
    region = torch.maximum(layers.shadow, layers.footprint)
    return masks.outline(region, style.stroke_px)


def _blob(layers: ShadowLayers, style: KnownStyle) -> KnownCanvas:
    n, dev = layers.canvas.size_px, layers.shadow.device
    img = compose.paint(compose.white(n, dev), layers.shadow, [style.shadow_gray] * 3)
    img = compose.paint(img, layers.footprint, style.footprint_rgb)
    region = torch.maximum(layers.shadow, layers.footprint)
    return KnownCanvas(
        image=img,
        blend_mask=region,
        erase_mask=masks.dilate(region, style.blob_erase_margin_px),
        contour=_contour(layers, style),
    )


def _contour_known(layers: ShadowLayers, style: KnownStyle) -> KnownCanvas:
    n, dev = layers.canvas.size_px, layers.shadow.device
    stroke = _contour(layers, style)
    img = compose.paint(compose.white(n, dev), stroke, style.stroke_rgb)
    img = compose.paint(img, layers.footprint, style.footprint_rgb)
    band = torch.maximum(masks.dilate(stroke, style.band_px), layers.footprint)
    return KnownCanvas(image=img, blend_mask=band, erase_mask=band, contour=stroke)


KINDS: Mapping[str, Callable[[ShadowLayers, KnownStyle], KnownCanvas]] = {
    "blob": _blob,
    "contour": _contour_known,
}


def build_known(kind: str, layers: ShadowLayers, style: KnownStyle) -> KnownCanvas:
    if kind not in KINDS:
        raise KeyError(f"unknown known-canvas kind {kind!r}; known: {sorted(KINDS)}")
    return KINDS[kind](layers, style)
