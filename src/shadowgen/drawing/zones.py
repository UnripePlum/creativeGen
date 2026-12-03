"""Partition of the paper into object, shadow and paper zones, and the ink-free background.

Contract
--------
``Zones.from_layers(layers)``: ``obj`` = footprint; ``shadow`` = cast shadow minus the object;
``paper`` = the rest. Masks are (1, H, W) in [0, 1] and sum to 1 per pixel.
``background(zones, palette, object_image=None) -> (3, H, W)``: paper luminance on paper, shadow
luminance in the shadow, and on the object either ``object_image`` or the stand-in colour.
``with_ink(zones, palette, ink, object_image=None) -> (3, H, W)``: that background darkened by
``ink`` on paper and shadow (ink in the object zone is ignored).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from shadowgen.drawing.constrained_types import PaletteSpec
from shadowgen.scene.types import ShadowLayers


@dataclass(frozen=True)
class Zones:
    obj: torch.Tensor
    shadow: torch.Tensor
    paper: torch.Tensor

    @staticmethod
    def from_layers(layers: ShadowLayers) -> "Zones":
        obj = layers.footprint.clamp(0, 1)
        shadow = (layers.shadow * (1 - obj)).clamp(0, 1)
        return Zones(obj=obj, shadow=shadow, paper=(1 - obj - shadow).clamp(0, 1))

    @property
    def cast(self) -> torch.Tensor:
        """Whole cast-shadow region, object included (its outline is the shadow edge)."""
        return (self.shadow + self.obj).clamp(0, 1)


def _gray_background(z: Zones, p: PaletteSpec) -> torch.Tensor:
    return z.paper * p.paper + z.shadow * p.shadow


def with_ink(
    z: Zones, p: PaletteSpec, ink: torch.Tensor, object_image: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    gray = _gray_background(z, p) * (1 - ink * (1 - z.obj))
    obj = z.obj.new_tensor(list(p.object_rgb)).view(3, 1, 1) if object_image is None else object_image
    return gray.expand(3, -1, -1) * (1 - z.obj) + obj * z.obj


def background(z: Zones, p: PaletteSpec, object_image: Optional[torch.Tensor] = None) -> torch.Tensor:
    return with_ink(z, p, torch.zeros_like(z.obj), object_image)
