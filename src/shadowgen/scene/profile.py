"""A smooth upright profile and the shadow it casts.

Contract
--------
Parts live in the x-z plane. +x is the nose, +z is up, thickness is along y.
``part_polygon(spec) -> ((x, z), ...)``. An ellipse uses center, radii, and
an optional rotation in degrees. A polygon uses ``points``.
``profile_faces`` extrudes each part into a front cap, a back cap, and side quads.
``shadow_polygons`` projects those outlines onto the paper without taking a
convex hull, so a beak stays a beak.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch

from shadowgen.scene.blocks import Shade, _color, _shade
from shadowgen.scene.faces import Face
from shadowgen.scene.shadow import shadow_xy
from shadowgen.scene.types import DirectionalLight


def part_polygon(spec: Mapping[str, object]) -> tuple[tuple[float, float], ...]:
    shape = str(spec["shape"])
    if shape == "ellipse":
        count = int(spec["n"])
        if count < 3:
            raise ValueError("ellipse needs at least 3 points")
        cx, cz = float(spec["cx"]), float(spec["cz"])
        rx, rz = float(spec["rx"]), float(spec["rz"])
        rot = math.radians(float(spec.get("rot_deg", 0.0)))
        cos_r, sin_r = math.cos(rot), math.sin(rot)
        points = []
        for i in range(count):
            theta = 2.0 * math.pi * i / count
            dx, dz = rx * math.cos(theta), rz * math.sin(theta)
            points.append((cx + dx * cos_r - dz * sin_r, cz + dx * sin_r + dz * cos_r))
        return tuple(points)
    if shape == "polygon":
        raw = spec["points"]
        points = tuple((float(point[0]), float(point[1])) for point in raw)
        if len(points) < 3:
            raise ValueError("polygon needs at least 3 points")
        return points
    raise ValueError(f"unknown profile shape {shape}")


def _ring(points: Sequence[tuple[float, float]], y: float) -> torch.Tensor:
    return torch.tensor([(x, y, z) for x, z in points], dtype=torch.float32)


def profile_faces(
    parts: Sequence[Mapping[str, object]],
    thick: float,
    colors: Mapping[str, Sequence[float]],
    light: DirectionalLight,
    shade: Shade,
) -> list[Face]:
    faces: list[Face] = []
    for spec in parts:
        polygon = part_polygon(spec)
        base = _color(str(spec["kind"]), colors)
        front = _shade((0.0, -1.0, 0.0), base, light, shade)
        back = _shade((0.0, 1.0, 0.0), base, light, shade)
        faces.append((_ring(polygon, 0.0), front))
        faces.append((_ring(polygon, thick), back))
        count = len(polygon)
        for i in range(count):
            x0, z0 = polygon[i]
            x1, z1 = polygon[(i + 1) % count]
            dx, dz = x1 - x0, z1 - z0
            length = math.hypot(dx, dz)
            if length < 1e-8:
                continue
            normal = (-dz / length, 0.0, dx / length)
            quad = torch.tensor(
                [(x0, 0.0, z0), (x1, 0.0, z1), (x1, thick, z1), (x0, thick, z0)],
                dtype=torch.float32,
            )
            faces.append((quad, _shade(normal, base, light, shade)))
    return faces


def shadow_polygons(
    parts: Sequence[Mapping[str, object]],
    thick: float,
    light: DirectionalLight,
    gray: float,
    lift: float,
) -> list[Face]:
    color = (gray, gray, gray)
    faces: list[Face] = []
    for spec in parts:
        polygon = part_polygon(spec)
        for y in (0.0, thick):
            projected = shadow_xy(_ring(polygon, y), light)
            lifted = torch.tensor(
                [(float(point[0]), float(point[1]), lift) for point in projected],
                dtype=torch.float32,
            )
            faces.append((lifted, color))
    return faces
