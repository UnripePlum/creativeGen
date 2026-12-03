"""Perspective scene layers as the paper the ink sampler draws on.

Contract
--------
``sampling_layers(scene, size_px) -> ShadowLayers``
- ``footprint`` is the object's perspective alpha (the visible object, not its top-down contact).
- ``shadow`` is the cast-shadow coverage, including the part under the object.
- ``object_rgb`` is the unpremultiplied object colour, 0 where alpha is 0.
- The paper window and the light are copied. Only the pixel size changes, by bilinear resize.
All three tensors are float in [0, 1]. ``size_px`` must be positive.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from shadowgen.scene.layers import SceneLayers
from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers

_ALPHA_EPS = 1e-4


def _resize(image: torch.Tensor, size_px: int) -> torch.Tensor:
    """``image`` is (C, H, W). Returns (C, size_px, size_px) in [0, 1]."""
    if image.shape[-1] == size_px and image.shape[-2] == size_px:
        return image.clamp(0, 1)
    out = F.interpolate(image[None], size=(size_px, size_px), mode="bilinear", align_corners=False)
    return out[0].clamp(0, 1)


def sampling_layers(scene: SceneLayers, size_px: int) -> ShadowLayers:
    if size_px <= 0:
        raise ValueError(f"size_px must be positive, got {size_px}")
    rgba = torch.from_numpy(np.ascontiguousarray(scene.object_rgba)).float() / 255
    alpha = rgba[..., 3]
    straight = torch.where(alpha[..., None] > _ALPHA_EPS, rgba[..., :3] / alpha[..., None].clamp_min(_ALPHA_EPS), 0)
    shadow = torch.from_numpy(np.ascontiguousarray(scene.shadow)).float() / 255
    return ShadowLayers(
        canvas=PaperCanvas(size_px, scene.window_extent, scene.window_center_xy),
        light=DirectionalLight(scene.light_azimuth_deg, scene.light_elevation_deg),
        shadow=_resize(shadow[None], size_px),
        footprint=_resize(alpha[None], size_px),
        object_rgb=_resize(straight.permute(2, 0, 1), size_px),
    )
