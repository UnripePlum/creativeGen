"""Cast shadow of a Gaussian object on the paper, in the shared ``ShadowLayers`` convention.

Contract
--------
``render_shadow_layers(g, light, canvas, settings, covars=None) -> ShadowLayers``; ``covars``
(N, 3, 3) overrides the covariances built from ``g.quats``/``g.scales`` (e.g. after a warp).
A directional light maps every point to its shadow by the affine shear
    S(x, y, z) = (x - z cot(e) cos(a), y - z cot(e) sin(a), z)
(``shadowgen.scene.types``). An affine map of a Gaussian is a Gaussian (mean S m, covariance
S Sigma S^T), so the shadow is the sheared Gaussians' alpha rasterised by the straight-down
orthographic camera, which is pixel-aligned with the canvas: no resampling, differentiable in
all Gaussian parameters. The footprint and ``object_rgb`` are the unsheared top-down render.
``object_rgb`` is premultiplied by the footprint (black where there is no object), so a consumer
composites it as ``object_rgb + (1 - footprint) * paper``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch

from shadowgen.object3d.cameras import topdown_ortho_camera
from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.render import RasterSettings, render
from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers


@dataclass(frozen=True)
class ShadowSettings:
    raster: RasterSettings
    camera_height: float  # must exceed the object's top plus the near plane

    @staticmethod
    def from_spec(spec: Mapping[str, Any]) -> "ShadowSettings":
        return ShadowSettings(RasterSettings.from_spec(spec["raster"]), float(spec["camera_height"]))


def shear_matrix(light: DirectionalLight, device: torch.device | str) -> torch.Tensor:
    cot = 1.0 / math.tan(math.radians(light.elevation_deg))
    a = math.radians(light.azimuth_deg)
    S = torch.eye(3, device=device)
    S[0, 2] = -cot * math.cos(a)
    S[1, 2] = -cot * math.sin(a)
    return S


def covariances(g: ActivatedGaussians) -> torch.Tensor:
    """(N, 3, 3) world covariances R diag(s^2) R^T from unit wxyz quaternions."""
    w, x, y, z = g.quats.unbind(-1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)
    return R @ torch.diag_embed(g.scales**2) @ R.transpose(-1, -2)


def _topdown(g: ActivatedGaussians, canvas: PaperCanvas, settings: ShadowSettings, S: torch.Tensor,
             cov: torch.Tensor):
    cam = topdown_ortho_camera(canvas, settings.camera_height)
    return render(g, cam, settings.raster, means=g.means @ S.T, covars=S @ cov @ S.T)


def render_shadow_layers(
    g: ActivatedGaussians, light: DirectionalLight, canvas: PaperCanvas, settings: ShadowSettings,
    covars: Optional[torch.Tensor] = None,
) -> ShadowLayers:
    device = g.means.device
    cov = covariances(g) if covars is None else covars
    shadow = _topdown(g, canvas, settings, shear_matrix(light, device), cov)
    top = _topdown(g, canvas, settings, torch.eye(3, device=device), cov)
    return ShadowLayers(
        canvas=canvas,
        light=light,
        shadow=shadow.alpha[0].permute(2, 0, 1).clamp(0, 1),
        footprint=top.alpha[0].permute(2, 0, 1).clamp(0, 1),
        object_rgb=top.rgb[0].permute(2, 0, 1).clamp(0, 1),
    )
