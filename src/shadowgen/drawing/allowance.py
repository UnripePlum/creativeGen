"""Where ink may stay on the paper: near the shadow, fading out far from it (Arm T).

Contract
--------
``ink_allowance(zones, spec) -> (1, H, W)`` in [0, 1]: 1 inside the shadow and on paper within
``near_frac`` x H of the cast-shadow region, falling linearly to 0 at ``far_frac`` x H, 0 beyond.
Distance is approximated on a ``grid_px`` grid by a ladder of disk dilations (``steps`` rungs),
then upsampled bilinearly. The object zone gets 0 (no ink on the object).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from shadowgen.drawing.components import dilate
from shadowgen.drawing.constrained_types import FarInkSpec
from shadowgen.drawing.zones import Zones


def ink_allowance(zones: Zones, spec: FarInkSpec) -> torch.Tensor:
    h = zones.cast.shape[-1]
    g = spec.grid_px
    cast = F.adaptive_max_pool2d(zones.cast.float().cpu()[None], g)[0, 0] > 0.5
    near, far = spec.near_frac * g, spec.far_frac * g
    allow = torch.zeros(g, g)
    for k in range(spec.steps, -1, -1):            # far rungs first, nearer rungs overwrite
        d = near + (far - near) * k / spec.steps
        allow[dilate(cast, d)] = 1.0 - k / spec.steps
    allow[cast] = 1.0
    up = F.interpolate(allow[None, None], size=(h, h), mode="bilinear", align_corners=False)[0]
    return (up.to(zones.obj.device) * (1 - zones.obj)).clamp(0, 1)
