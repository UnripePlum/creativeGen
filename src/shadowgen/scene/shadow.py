"""Cast shadows of point sets onto the paper (see the frame conventions in ``scene.types``).

Contract
--------
``shadow_xy(points, light) -> (N, 2)``: where each point's shadow lands on z = 0.
``fit_canvas(points, light, size_px, margin_frac) -> PaperCanvas``: square canvas centred on the
bounding box of shadow and footprint, side = longest bbox side * (1 + 2 * margin_frac).
``rasterize_xy(xy, canvas, point_radius) -> (1, H, W)``: binary coverage; each point is a disk
of world radius ``point_radius`` (use about 0.75 * the sampling pitch so a grid has no holes).
``cast_shadow(points, light, canvas, point_radius) -> ShadowLayers``: shadow = projection along the
light, footprint = vertical projection, both as {0, 1} float tensors on the points' device.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers


def shadow_offset_per_height(light: DirectionalLight) -> tuple[float, float]:
    """(dx, dy) moved per unit height: -cot(elevation) * (cos az, sin az)."""
    el, az = math.radians(light.elevation_deg), math.radians(light.azimuth_deg)
    cot = math.cos(el) / math.sin(el)
    return -cot * math.cos(az), -cot * math.sin(az)


def shadow_xy(points: torch.Tensor, light: DirectionalLight) -> torch.Tensor:
    dx, dy = shadow_offset_per_height(light)
    z = points[:, 2]
    return torch.stack([points[:, 0] + z * dx, points[:, 1] + z * dy], dim=-1)


def fit_canvas(
    points: torch.Tensor, light: DirectionalLight, size_px: int, margin_frac: float
) -> PaperCanvas:
    xy = torch.cat([shadow_xy(points, light), points[:, :2]], dim=0)
    lo, hi = xy.min(0).values, xy.max(0).values
    side = float((hi - lo).max()) * (1.0 + 2.0 * margin_frac)
    c = (lo + hi) / 2
    return PaperCanvas(size_px=size_px, extent=side, center_xy=(float(c[0]), float(c[1])))


def world_to_pixel(xy: torch.Tensor, canvas: PaperCanvas) -> torch.Tensor:
    """Continuous (row, col) coordinates; integer values are pixel centres."""
    cx, cy = canvas.center_xy
    scale = canvas.size_px / canvas.extent
    col = (xy[:, 0] - (cx - canvas.extent / 2)) * scale - 0.5
    row = ((cy + canvas.extent / 2) - xy[:, 1]) * scale - 0.5
    return torch.stack([row, col], dim=-1)


def disk_kernel(radius_px: float, device: torch.device | str = "cpu") -> torch.Tensor:
    r = max(int(math.ceil(radius_px)), 0)
    ax = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    d2 = ax[:, None] ** 2 + ax[None, :] ** 2
    return (d2 <= radius_px**2 + 1e-6).float()[None, None]


def rasterize_xy(xy: torch.Tensor, canvas: PaperCanvas, point_radius: float) -> torch.Tensor:
    n = canvas.size_px
    rc = world_to_pixel(xy, canvas).round().long()
    ok = (rc[:, 0] >= 0) & (rc[:, 0] < n) & (rc[:, 1] >= 0) & (rc[:, 1] < n)
    rc = rc[ok]
    hits = torch.zeros(n * n, dtype=torch.float32, device=xy.device)
    hits[rc[:, 0] * n + rc[:, 1]] = 1.0
    hits = hits.view(1, 1, n, n)
    k = disk_kernel(point_radius * n / canvas.extent, device=xy.device)
    cov = F.conv2d(hits, k, padding=k.shape[-1] // 2) > 0
    return cov.float()[0]


def cast_shadow(
    points: torch.Tensor, light: DirectionalLight, canvas: PaperCanvas, point_radius: float
) -> ShadowLayers:
    return ShadowLayers(
        canvas=canvas,
        light=light,
        shadow=rasterize_xy(shadow_xy(points, light), canvas, point_radius),
        footprint=rasterize_xy(points[:, :2], canvas, point_radius),
    )
