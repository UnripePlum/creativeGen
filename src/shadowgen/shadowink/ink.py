"""Scene layers -> condition image, and generated image -> ink -> composite on the scene.

All of this is automatic pipeline code (course rule: no manual editing).

Contract
--------
``scene_condition(shadow, object_alpha, spec, size) -> (3, size, size)``
    ``shadow`` and ``object_alpha`` are (H, W) coverages in [0, 1]. Paper, the shadow in
    ``shadow_gray``, the object's silhouette in ``occluder_gray`` on top: the picture the
    module was trained to complete.
``extract_ink(image, low, high) -> (1, H, W)``
    Ink coverage from luminance: 1 at or below ``low``, 0 at or above ``high``, linear between.
``shadowed(lines, shadow, shadow_gray) -> (3, H, W)``
    A saved lines image with the cast shadow dimming it and no object: what the page shows
    once the object is lifted but its shadow stays. Used for scoring only.
``composite(ink, shadow, object_rgba, shadow_gray, ink_level) -> (3, H, W)``
    Paper, ink, then the cast shadow dimming both, then the object. ``ink`` is resized to the
    scene (resize only). ``object_rgba`` is (4, H, W) premultiplied.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from shadowgen.drawing.compose import darken
from shadowgen.shadowink.pairs import PairSpec

LUMA = (0.299, 0.587, 0.114)


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(x[None], size=(size, size), mode="bilinear", antialias=True, align_corners=False)[0]


def scene_condition(shadow: torch.Tensor, object_alpha: torch.Tensor, spec: PairSpec, size: int) -> torch.Tensor:
    gray = spec.paper * (1 - shadow) + spec.shadow_gray * shadow
    gray = gray * (1 - object_alpha) + spec.occluder_gray * object_alpha
    return resize(gray[None], size).clamp(0, 1).repeat(3, 1, 1)


def extract_ink(image: torch.Tensor, low: float, high: float) -> torch.Tensor:
    weights = image.new_tensor(LUMA).view(3, 1, 1)
    luminance = (image * weights).sum(dim=0, keepdim=True)
    return ((high - luminance) / (high - low)).clamp(0, 1)


def composite(ink: torch.Tensor, shadow: torch.Tensor, object_rgba: torch.Tensor,
              shadow_gray: float, ink_level: float) -> torch.Tensor:
    size = shadow.shape[-1]
    ink = resize(ink, size).clamp(0, 1)
    lines = (1 - ink * (1 - ink_level)).repeat(3, 1, 1)
    lit = darken(lines, shadow[None], shadow_gray)
    return object_rgba[:3] + (1 - object_rgba[3:]) * lit


def lines_only(ink: torch.Tensor, ink_level: float) -> torch.Tensor:
    """The drawing by itself on white paper (what the page looks like without the object)."""
    return (1 - ink * (1 - ink_level)).repeat(3, 1, 1)


def shadowed(lines: torch.Tensor, shadow: torch.Tensor, shadow_gray: float) -> torch.Tensor:
    return darken(resize(lines, shadow.shape[-1]).clamp(0, 1), shadow[None], shadow_gray)
