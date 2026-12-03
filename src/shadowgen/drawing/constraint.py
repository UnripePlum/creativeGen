"""Composite constraint: project an image onto {paper x shadow + black ink, object stand-in}.

Contract
--------
``CompositeConstraint(zones, palette, ink, allow=None, object_image=None)``; ``allow`` (1, H, W) in
[0, 1] scales the ink strength (Arm T: ink far from the shadow is suppressed; see
``drawing.allowance``); ``object_image`` (3, H, W) replaces the flat object stand-in when the
object is a real render. ``project(image (3, H, W) in [0, 1], progress in [0, 1]) -> (3, H, W)``:
  a   = ink strength of the image's luminance, softness scheduled by ``progress``;
  out = background * (1 - a) on paper and shadow (gray shadow stays, black ink allowed in both;
        mid-gray outside the shadow is not ink, so it becomes paper); object stand-in, no ink,
        on the object.
Raises ``ValueError`` if the ink band could ever reach the shadow luminance (the gray body must
never be read as ink).
"""
from __future__ import annotations

from typing import Optional

import torch

from shadowgen.drawing.constrained_types import InkSpec, PaletteSpec
from shadowgen.drawing.ink import ink_strength, luminance, softness_at
from shadowgen.drawing.zones import Zones, with_ink


class CompositeConstraint:
    def __init__(
        self, zones: Zones, palette: PaletteSpec, ink: InkSpec,
        allow: Optional[torch.Tensor] = None, object_image: Optional[torch.Tensor] = None,
    ):
        top = ink.center + max(ink.softness_start, ink.softness_end) / 2
        if top >= palette.shadow:
            raise ValueError(
                f"ink band reaches luminance {top:.3f} >= shadow {palette.shadow}; lower ink.center/softness"
            )
        self.zones, self.palette, self.ink = zones, palette, ink
        self.object_image = object_image
        self.allow = (1 - zones.obj) if allow is None else allow * (1 - zones.obj)

    def ink_map(self, image: torch.Tensor, progress: float) -> torch.Tensor:
        a = ink_strength(luminance(image), self.ink.center, softness_at(self.ink, progress))
        return a * self.allow

    def project(self, image: torch.Tensor, progress: float) -> torch.Tensor:
        return with_ink(self.zones, self.palette, self.ink_map(image, progress), self.object_image)
