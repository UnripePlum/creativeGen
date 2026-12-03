"""Final automatic assembly of a v2 sample (pipeline code; no manual edits).

Contract
--------
``assemble(decoded, zones, palette, ink, edge_band_px, allow=None, crisp=None) -> Assembled``:
  ink        = ink strength of the decoded image at progress 1 (final softness), zero on the
               object and, if ``edge_band_px`` > 0, within a band of that half-width around the
               cast-shadow boundary (the shadow's own edge replaces a drawn outline there);
               with ``crisp`` the ink is the crisp binary mask (``drawing.crisp_ink``) instead of the
               smooth ink strength; with ``allow`` it is multiplied by the allowance;
  lines      = paper * (1 - ink)  (the drawing alone on white paper);
  composite  = background * (1 - ink) with the object stand-in, or ``object_image`` when given.
Also reports mean ink coverage inside the shadow and on the paper.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from shadowgen.drawing.base_image import shadow_edge
from shadowgen.drawing.constrained_types import InkSpec, PaletteSpec
from shadowgen.drawing.crisp_ink import CrispInkSpec, crisp_ink
from shadowgen.drawing.ink import ink_strength, luminance
from shadowgen.drawing.zones import Zones, with_ink


@dataclass(frozen=True)
class Assembled:
    ink: torch.Tensor        # (1, H, W)
    lines: torch.Tensor      # (3, H, W)
    composite: torch.Tensor  # (3, H, W)
    ink_in_shadow: float     # mean ink over shadow pixels
    ink_on_paper: float      # mean ink over paper pixels


def _masked_mean(x: torch.Tensor, m: torch.Tensor) -> float:
    return float((x * m).sum() / m.sum().clamp_min(1e-6))


def assemble(
    decoded: torch.Tensor, zones: Zones, palette: PaletteSpec, ink: InkSpec, edge_band_px: float,
    allow: Optional[torch.Tensor] = None, crisp: Optional[CrispInkSpec] = None,
    object_image: Optional[torch.Tensor] = None,
) -> Assembled:
    if crisp is not None:
        a = crisp_ink(decoded, crisp)[None].float().to(decoded.device)
    else:
        a = ink_strength(luminance(decoded), ink.center, ink.softness_end)
    a = a * (1 - zones.obj)
    if allow is not None:
        a = a * allow
    if edge_band_px > 0:
        a = a * (1 - shadow_edge(zones, 2 * edge_band_px))
    lines = (palette.paper * (1 - a)).expand(3, -1, -1)
    return Assembled(
        ink=a, lines=lines, composite=with_ink(zones, palette, a, object_image),
        ink_in_shadow=_masked_mean(a, zones.shadow), ink_on_paper=_masked_mean(a, zones.paper),
    )
