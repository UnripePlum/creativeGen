"""Flat-shaded boxes standing on the paper, and the shadow each box casts.

Contract
--------
``expand_rects(rects) -> (BlockCell, ...)``. Each rect is ``x0, x1, z0, z1, kind``
with a half-open footprint in cell units. Nose is +x, up is +z, thickness is along y.
``block_faces(cells, thick, colors, light, shade) -> faces`` for ``rasterize_faces``.
A kind missing from ``colors`` uses ``colors["body"]``.
``shadow_faces(cells, thick, light, gray, lift) -> faces`` lie on the paper.
``paper_square(point, half, light, color, lift)`` is a square at that point's shadow.
``wall_square(x, z, half_x, half_z, y, color)`` is a square on a constant-y plane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from shadowgen.scene.faces import Face
from shadowgen.scene.shadow import shadow_xy
from shadowgen.scene.types import DirectionalLight


@dataclass(frozen=True)
class BlockCell:
    x: int
    z: int
    kind: str


@dataclass(frozen=True)
class Shade:
    floor: float
    gain: float


def expand_rects(rects: Sequence[Mapping[str, object]]) -> tuple[BlockCell, ...]:
    cells: list[BlockCell] = []
    for rect in rects:
        x0, x1 = int(rect["x0"]), int(rect["x1"])
        z0, z1 = int(rect["z0"]), int(rect["z1"])
        kind = str(rect["kind"])
        if x1 <= x0 or z1 <= z0:
            raise ValueError(f"empty rect {rect}")
        for x in range(x0, x1):
            for z in range(z0, z1):
                cells.append(BlockCell(x, z, kind))
    return tuple(cells)


def _light_dir(light: DirectionalLight) -> tuple[float, float, float]:
    el, az = math.radians(light.elevation_deg), math.radians(light.azimuth_deg)
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def _shade(normal: tuple[float, float, float], base: Sequence[float], light: DirectionalLight, shade: Shade) -> tuple[float, float, float]:
    direction = _light_dir(light)
    lit = max(0.0, normal[0] * direction[0] + normal[1] * direction[1] + normal[2] * direction[2])
    gain = shade.floor + shade.gain * lit
    return tuple(float(c) * gain for c in base)


def _color(kind: str, colors: Mapping[str, Sequence[float]]) -> Sequence[float]:
    if "body" not in colors:
        raise KeyError("colors needs a body entry")
    return colors.get(kind, colors["body"])


def block_faces(
    cells: Sequence[BlockCell],
    thick: float,
    colors: Mapping[str, Sequence[float]],
    light: DirectionalLight,
    shade: Shade,
) -> list[Face]:
    faces: list[Face] = []
    quads = (
        ([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], (0.0, -1.0, 0.0)),
        ([(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], (0.0, 1.0, 0.0)),
        ([(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], (0.0, 0.0, -1.0)),
        ([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], (0.0, 0.0, 1.0)),
        ([(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], (-1.0, 0.0, 0.0)),
        ([(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], (1.0, 0.0, 0.0)),
    )
    for cell in cells:
        base = _color(cell.kind, colors)
        corners = {
            (ix, iy, iz): (float(cell.x + ix), iy * thick, float(cell.z + iz))
            for ix in (0, 1)
            for iy in (0, 1)
            for iz in (0, 1)
        }
        for idxs, normal in quads:
            pts = torch.tensor([corners[i] for i in idxs], dtype=torch.float32)
            faces.append((pts, _shade(normal, base, light, shade)))
    return faces


def _hull(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = sorted(set(points))

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def shadow_faces(
    cells: Sequence[BlockCell], thick: float, light: DirectionalLight, gray: float, lift: float
) -> list[Face]:
    color = (gray, gray, gray)
    faces: list[Face] = []
    for cell in cells:
        corners = [
            (cell.x + ix, iy * thick, cell.z + iz)
            for ix in (0, 1)
            for iy in (0, 1)
            for iz in (0, 1)
        ]
        xy = shadow_xy(torch.tensor(corners, dtype=torch.float32), light)
        ring = _hull([(float(p[0]), float(p[1])) for p in xy.tolist()])
        lifted = torch.tensor([(px, py, lift) for px, py in ring], dtype=torch.float32)
        faces.append((lifted, color))
    return faces


def paper_square(
    point: Sequence[float], half: float, light: DirectionalLight, color: Sequence[float], lift: float
) -> Face:
    xy = shadow_xy(torch.tensor([list(point)], dtype=torch.float32), light)[0]
    cx, cy = float(xy[0]), float(xy[1])
    ring = [
        (cx - half, cy - half, lift),
        (cx + half, cy - half, lift),
        (cx + half, cy + half, lift),
        (cx - half, cy + half, lift),
    ]
    return (torch.tensor(ring, dtype=torch.float32), tuple(float(c) for c in color))


def wall_square(x: float, z: float, half_x: float, half_z: float, y: float, color: Sequence[float]) -> Face:
    ring = [
        (x - half_x, y, z - half_z),
        (x + half_x, y, z - half_z),
        (x + half_x, y, z + half_z),
        (x - half_x, y, z + half_z),
    ]
    return (torch.tensor(ring, dtype=torch.float32), tuple(float(c) for c in color))
