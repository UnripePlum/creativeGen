"""Auto-framing: choose the paper canvas so object + shadow fit, the object sits near a corner and
the shadow covers a target fraction of the canvas.

Contract
--------
``frame_canvas(points, light, size_px, target_shadow_frac, margin_frac, point_radius, tie_sign)``
-> ``PaperCanvas``:
  1. extent E = max(sqrt(shadow_area / target_shadow_frac), bbox_side / (1 - 2 * margin_frac)),
     where shadow_area is the cast-shadow area outside the footprint (world units^2, measured by
     rasterising on a tight canvas) and bbox_side the longest side of the shadow+footprint box;
     so the target fraction is met unless the scene would not fit, in which case it fits instead.
  2. the object goes to the corner opposite to the shadow direction: on each axis the box edge on
     that side sits ``margin_frac * E`` from the canvas edge. When the shadow has no component on
     an axis, ``tie_sign`` (+1 / -1) picks the side.
"""
from __future__ import annotations

import math

import torch

from shadowgen.scene.shadow import cast_shadow, fit_canvas, shadow_offset_per_height, shadow_xy
from shadowgen.scene.types import DirectionalLight, PaperCanvas

MEASURE_PX = 512   # raster size used to measure the shadow area
AXIS_EPS = 1e-6


def shadow_area(points: torch.Tensor, light: DirectionalLight, point_radius: float) -> float:
    c = fit_canvas(points, light, MEASURE_PX, 0.0)
    layers = cast_shadow(points, light, c, point_radius)
    outside = layers.shadow * (1 - layers.footprint)
    return float(outside.sum()) * (c.extent / c.size_px) ** 2


def frame_canvas(
    points: torch.Tensor,
    light: DirectionalLight,
    size_px: int,
    target_shadow_frac: float,
    margin_frac: float,
    point_radius: float,
    tie_sign: int,
) -> PaperCanvas:
    xy = torch.cat([shadow_xy(points, light), points[:, :2]], dim=0)
    lo, hi = xy.min(0).values, xy.max(0).values
    side = float((hi - lo).max())
    extent = max(
        math.sqrt(shadow_area(points, light, point_radius) / target_shadow_frac),
        side / (1 - 2 * margin_frac),
    )
    dx, dy = shadow_offset_per_height(light)
    centre = []
    for k, d in enumerate((dx, dy)):
        s = -math.copysign(1.0, d) if abs(d) > AXIS_EPS else float(tie_sign)  # object side
        edge = float(hi[k]) if s > 0 else float(lo[k])
        centre.append(edge - s * (extent / 2 - margin_frac * extent))
    return PaperCanvas(size_px=size_px, extent=extent, center_xy=(centre[0], centre[1]))
