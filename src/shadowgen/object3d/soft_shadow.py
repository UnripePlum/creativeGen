"""Shadows that sit an object on the paper: a soft cast shadow and a contact shadow under its base.

A real lamp is not a point: averaging the hard shadow over light directions spread over a small
disc gives a shadow that is crisp where the object touches the paper and softens with distance
(penumbra). Light arriving from almost straight above, averaged the same way, darkens the paper
right under and around the base (contact shadow), which is what makes an object look set down
rather than pasted on. Both are renders of the object itself; nothing is painted by hand.

Contract
--------
``light_disc(light, spread_deg, samples) -> list[DirectionalLight]``: the centre direction plus
directions on a sunflower pattern within ``spread_deg`` of it (deterministic).
``soft_shadow(g, light, canvas, settings, spread_deg, samples) -> (1, H, W)`` mean coverage.
``contact_shadow(g, canvas, settings, spec) -> (1, H, W)`` mean coverage under lights at
``spec.elevation_deg`` from ``spec.samples`` azimuths, blurred by ``spec.blur_px``.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
from shadowgen.scene.types import DirectionalLight, PaperCanvas

GOLDEN = math.pi * (3 - math.sqrt(5))


def light_disc(light: DirectionalLight, spread_deg: float, samples: int) -> list[DirectionalLight]:
    out = [light]
    for i in range(1, samples):
        r = spread_deg * math.sqrt(i / max(samples - 1, 1))
        a = i * GOLDEN
        elevation = min(max(light.elevation_deg + r * math.sin(a), 1.0), 89.0)
        azimuth = light.azimuth_deg + r * math.cos(a) / max(math.cos(math.radians(light.elevation_deg)), 1e-3)
        out.append(DirectionalLight(azimuth, elevation))
    return out


@torch.no_grad()
def soft_shadow(g: ActivatedGaussians, light: DirectionalLight, canvas: PaperCanvas, settings: ShadowSettings,
                spread_deg: float, samples: int) -> torch.Tensor:
    lights = light_disc(light, spread_deg, samples)
    return torch.stack([render_shadow_layers(g, l, canvas, settings).shadow for l in lights]).mean(0)


def _blur(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
    if sigma_px <= 0:
        return x
    r = int(math.ceil(3 * sigma_px))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma_px) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))[0]


@torch.no_grad()
def contact_shadow(g: ActivatedGaussians, canvas: PaperCanvas, settings: ShadowSettings,
                   spec: Mapping[str, Any]) -> torch.Tensor:
    n = int(spec["samples"])
    lights = [DirectionalLight(360.0 * k / n, float(spec["elevation_deg"])) for k in range(n)]
    cover = torch.stack([render_shadow_layers(g, l, canvas, settings).shadow for l in lights]).mean(0)
    return _blur(cover, float(spec["blur_px"]) * canvas.size_px / 512.0)
