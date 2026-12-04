"""Shared paper-space types: the contract between shadow producers (primitives, 3D Gaussians)
and consumers (drawing generator, compositor).

World frame: right-handed, z up. The paper is the plane z = 0 and objects rest on it.
Raster frame: square image, row 0 at +y (top), column 0 at -x (left).
Pixel centres: x_j = cx - extent/2 + (j + 0.5) * extent / size_px,
               y_i = cy + extent/2 - (i + 0.5) * extent / size_px.
A point (x, y, z) casts its shadow at
    (x - z * cot(elevation) * cos(azimuth), y - z * cot(elevation) * sin(azimuth)).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class PaperCanvas:
    """Square region of the paper that is rasterised."""
    size_px: int                    # H = W
    extent: float                   # side length in world units
    center_xy: tuple[float, float]  # world xy at the canvas centre


@dataclass(frozen=True)
class DirectionalLight:
    """Parallel light. azimuth_deg is where the light comes FROM, measured in the ground
    plane from +x towards +y; elevation_deg is its angle above the paper, in (0, 90]."""
    azimuth_deg: float
    elevation_deg: float


@dataclass(frozen=True)
class ShadowLayers:
    """Paper-space layers: float tensors in [0, 1], shape (1, H, W), all on one device."""
    canvas: PaperCanvas
    light: DirectionalLight
    shadow: torch.Tensor                       # cast-shadow coverage on the paper
    footprint: torch.Tensor                    # top-down coverage of the object itself
    object_rgb: Optional[torch.Tensor] = None  # (3, H, W) top-down view of the object, if any
