"""Build a ``ShadowFamily`` from a code-built primitive (see ``scene.family`` for the convention).

Contract
--------
``primitive_family(name, spec, elevations_deg, yaws_deg, canvas_px, px_per_world, point_spacing,
point_radius_frac) -> ShadowFamily``: for every (elevation, yaw) pair, in row-major order
(elevation outer), the solid is rotated by ``yaw`` about the vertical axis through its
ground-contact centre (the origin) and its shadow is cast towards +x on a canvas centred on the
origin. ``object_rgb`` is zeros (primitives carry no colour).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from shadowgen.scene.family import FamilyEntry, ShadowFamily
from shadowgen.scene.primitives import build_solid, sample_points
from shadowgen.scene.shadow import cast_shadow
from shadowgen.scene.types import DirectionalLight, PaperCanvas

LIGHT_FROM_DEG = 180.0  # light from -x, so the shadow falls towards +x (canonical)


def rotate_yaw(points: torch.Tensor, yaw_deg: float) -> torch.Tensor:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    rot = points.new_tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ rot.T


def _u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


def primitive_family(
    name: str,
    spec: Mapping[str, Any],
    elevations_deg: Sequence[float],
    yaws_deg: Sequence[float],
    canvas_px: int,
    px_per_world: float,
    point_spacing: float,
    point_radius_frac: float,
) -> ShadowFamily:
    pts = sample_points(build_solid(spec), point_spacing)
    canvas = PaperCanvas(size_px=canvas_px, extent=canvas_px / px_per_world, center_xy=(0.0, 0.0))
    entries, shadows, feet = [], [], []
    for el in elevations_deg:
        for yaw in yaws_deg:
            layers = cast_shadow(rotate_yaw(pts, yaw), DirectionalLight(LIGHT_FROM_DEG, el), canvas,
                                 point_radius_frac * point_spacing)
            entries.append(FamilyEntry(len(entries), float(el), float(yaw)))
            shadows.append(_u8(layers.shadow[0]))
            feet.append(_u8(layers.footprint[0]))
    n = len(entries)
    return ShadowFamily(
        canvas_px=canvas_px, px_per_world=px_per_world,
        source={"kind": "primitive", "name": name, "spec": dict(spec)},
        entries=tuple(entries), shadow=np.stack(shadows), footprint=np.stack(feet),
        object_rgb=np.zeros((n, canvas_px, canvas_px, 3), dtype=np.uint8),
    )
