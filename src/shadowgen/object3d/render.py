"""Differentiable rasterisation of activated Gaussians with gsplat.

Contract
--------
``render(g, cams, settings, backgrounds=None, means=None, covars=None) -> Render`` returns
colour (C, H, W, 3) composited over ``backgrounds`` (C, 3) (black if None, i.e. premultiplied)
and alpha (C, H, W, 1). Passing ``means``/``covars`` overrides the Gaussians' own geometry
(used by the shadow renderer to rasterise an affinely sheared copy).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
from gsplat import rasterization

from shadowgen.object3d.cameras import CameraBatch
from shadowgen.object3d.gaussians import ActivatedGaussians


@dataclass(frozen=True)
class RasterSettings:
    near_plane: float
    far_plane: float
    eps2d: float

    @staticmethod
    def from_spec(spec: Mapping[str, Any]) -> "RasterSettings":
        return RasterSettings(float(spec["near_plane"]), float(spec["far_plane"]), float(spec["eps2d"]))


@dataclass(frozen=True)
class Render:
    rgb: torch.Tensor    # (C, H, W, 3)
    alpha: torch.Tensor  # (C, H, W, 1)
    info: dict


def render(
    g: ActivatedGaussians,
    cams: CameraBatch,
    settings: RasterSettings,
    backgrounds: Optional[torch.Tensor] = None,
    means: Optional[torch.Tensor] = None,
    covars: Optional[torch.Tensor] = None,
) -> Render:
    device = g.means.device
    cams = cams.to(device)
    rgb, alpha, info = rasterization(
        means=g.means if means is None else means,
        quats=None if covars is not None else g.quats,
        scales=None if covars is not None else g.scales,
        opacities=g.opacities,
        colors=g.colors,
        viewmats=cams.viewmats,
        Ks=cams.Ks,
        width=cams.width,
        height=cams.height,
        near_plane=settings.near_plane,
        far_plane=settings.far_plane,
        eps2d=settings.eps2d,
        backgrounds=backgrounds,
        camera_model=cams.model,
        covars=covars,
        packed=False,  # gsplat 1.5.3 rejects per-camera backgrounds in packed mode
    )
    return Render(rgb=rgb, alpha=alpha, info=info)
