"""Flat quads for everyday solids: a mug, a bottle, a pear, and an apple.

Contract
--------
``mug_faces(spec, light_dir) -> list[(points (4, 3), color (3,))]``.
``spec`` keys: radius, height, handle_major_radius, handle_minor_radius, handle_height_frac,
and optional ceramic (3,) and opening (3,). ``light_dir`` is the direction toward the light.
The handle sits on +y, in the y-z plane, matching ``primitives._mug``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch

_CERAMIC = (0.94, 0.92, 0.88)
_OPENING = (0.55, 0.42, 0.36)


def _shade(normal: Sequence[float], light_dir: torch.Tensor, color: Sequence[float]) -> tuple[float, float, float]:
    n = light_dir.new_tensor(normal)
    n = n / n.norm().clamp(min=1e-6)
    lambert = float((n * light_dir).sum().clamp(0, 1))
    gain = 0.42 + 0.58 * lambert
    return tuple(float(c) * gain for c in color)  # type: ignore[return-value]


def _light_dir(azimuth_deg: float, elevation_deg: float) -> torch.Tensor:
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return torch.tensor([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def mug_faces(spec: Mapping[str, Any], azimuth_deg: float, elevation_deg: float, n_wall: int = 48, n_tube: int = 28) -> list[tuple[torch.Tensor, tuple[float, float, float]]]:
    """Quads of one mug. Sizes come from ``spec``."""
    radius, height = float(spec["radius"]), float(spec["height"])
    major, minor = float(spec["handle_major_radius"]), float(spec["handle_minor_radius"])
    ceramic = tuple(spec.get("ceramic", _CERAMIC))
    opening = tuple(spec.get("opening", _OPENING))
    light = _light_dir(azimuth_deg, elevation_deg)
    faces: list[tuple[torch.Tensor, tuple[float, float, float]]] = []

    def quad(pts: list[tuple[float, float, float]], normal: tuple[float, float, float], color: Sequence[float]) -> None:
        faces.append((torch.tensor(pts, dtype=torch.float32), _shade(normal, light, color)))

    for i in range(n_wall):
        a0, a1 = 2 * math.pi * i / n_wall, 2 * math.pi * (i + 1) / n_wall
        c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        mid = (a0 + a1) / 2
        normal = (math.cos(mid), math.sin(mid), 0.0)
        quad(
            [(radius * c0, radius * s0, 0.0), (radius * c1, radius * s1, 0.0),
             (radius * c1, radius * s1, height), (radius * c0, radius * s0, height)],
            normal, ceramic,
        )
        inner = radius * 0.72
        quad(
            [(radius * c0, radius * s0, height), (radius * c1, radius * s1, height),
             (inner * c1, inner * s1, height), (inner * c0, inner * s0, height)],
            (0.0, 0.0, 1.0), ceramic,
        )
    # the opening is a disk just under the rim so the wall does not hide it
    for i in range(n_wall):
        a0, a1 = 2 * math.pi * i / n_wall, 2 * math.pi * (i + 1) / n_wall
        inner = radius * 0.72
        quad(
            [(0.0, 0.0, height - 0.01), (inner * math.cos(a0), inner * math.sin(a0), height - 0.01),
             (inner * math.cos(a1), inner * math.sin(a1), height - 0.01), (0.0, 0.0, height - 0.01)],
            (0.0, 0.0, 1.0), opening,
        )

    cy, cz = radius, height * float(spec["handle_height_frac"])
    for i in range(n_tube):
        u0, u1 = 2 * math.pi * i / n_tube, 2 * math.pi * (i + 1) / n_tube
        for j in range(n_tube):
            v0, v1 = 2 * math.pi * j / n_tube, 2 * math.pi * (j + 1) / n_tube
            ring = []
            for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
                ring.append((
                    minor * math.sin(v),
                    cy + (major + minor * math.cos(v)) * math.cos(u),
                    cz + (major + minor * math.cos(v)) * math.sin(u),
                ))
            um, vm = (u0 + u1) / 2, (v0 + v1) / 2
            center = (0.0, cy + major * math.cos(um), cz + major * math.sin(um))
            normal = tuple(ring[0][k] - center[k] for k in range(3))
            quad(ring, normal, ceramic)  # type: ignore[arg-type]
    return faces


def bottle_faces(
    spec: Mapping[str, Any], azimuth_deg: float, elevation_deg: float, n_wall: int = 48
) -> list[tuple[torch.Tensor, tuple[float, float, float]]]:
    """Quads of one bottle: body, shoulder, neck, lip. Sizes come from ``spec``."""
    glass = tuple(spec.get("glass", (0.22, 0.48, 0.36)))
    light = _light_dir(azimuth_deg, elevation_deg)
    rb, hb = float(spec["body_radius"]), float(spec["body_height"])
    rn = float(spec["neck_radius"])
    hs, hn = float(spec["shoulder_height"]), float(spec["neck_height"])
    lip = float(spec.get("lip", 0.0))
    bands = [(rb, rb, 0.0, hb), (rb, rn, hb, hb + hs), (rn, rn, hb + hs, hb + hs + hn)]
    if lip > 0:
        z = hb + hs + hn
        bands.append((rn, rn * 1.25, z, z + lip))
    faces: list[tuple[torch.Tensor, tuple[float, float, float]]] = []
    for r0, r1, z0, z1 in bands:
        for i in range(n_wall):
            a0, a1 = 2 * math.pi * i / n_wall, 2 * math.pi * (i + 1) / n_wall
            c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
            pts = [
                (r0 * c0, r0 * s0, z0), (r0 * c1, r0 * s1, z0),
                (r1 * c1, r1 * s1, z1), (r1 * c0, r1 * s0, z1),
            ]
            mid = (a0 + a1) / 2
            normal = (math.cos(mid), math.sin(mid), (r0 - r1) / max(z1 - z0, 1e-4))
            faces.append((torch.tensor(pts, dtype=torch.float32), _shade(normal, light, glass)))
    return faces


_STEM = (0.42, 0.28, 0.14)


def pear_faces(
    spec: Mapping[str, Any], azimuth_deg: float, elevation_deg: float, n_wall: int = 36
) -> list[tuple[torch.Tensor, tuple[float, float, float]]]:
    """Quads of one pear: a body sphere, an overlapping side sphere, and a short stem.

    ``spec`` keys: body_radius, body_center (3,), head_radius, head_center (3,),
    stem_top (3,), stem_height, and optional stem_radius, color (3,), stem_color (3,).
    The side sphere is what gives the cast shadow a head. Sizes come from ``spec``.
    """
    color = tuple(spec.get("color", (0.79, 0.72, 0.20)))
    stem_color = tuple(spec.get("stem_color", _STEM))
    light = _light_dir(azimuth_deg, elevation_deg)
    faces: list[tuple[torch.Tensor, tuple[float, float, float]]] = []
    faces.extend(_sphere_faces(spec["body_center"], float(spec["body_radius"]), color, light, n_wall))
    faces.extend(_sphere_faces(spec["head_center"], float(spec["head_radius"]), color, light, n_wall))
    faces.extend(
        _stem_faces(
            spec["stem_top"],
            float(spec["stem_height"]),
            float(spec.get("stem_radius", 0.028)),
            stem_color,
            light,
        )
    )
    return faces


def _sphere_faces(center, radius: float, color, light: torch.Tensor, n: int):
    cx, cy, cz = (float(v) for v in center)
    faces = []
    for i in range(n):
        u0, u1 = math.pi * i / n, math.pi * (i + 1) / n
        for j in range(n * 2):
            v0 = 2 * math.pi * j / (n * 2)
            v1 = 2 * math.pi * (j + 1) / (n * 2)
            pts = []
            for u, v in ((u0, v0), (u0, v1), (u1, v1), (u1, v0)):
                st, ct = math.sin(u), math.cos(u)
                pts.append((cx + radius * st * math.cos(v), cy + radius * st * math.sin(v), cz + radius * ct))
            mu, mv = (u0 + u1) / 2, (v0 + v1) / 2
            normal = (math.sin(mu) * math.cos(mv), math.sin(mu) * math.sin(mv), math.cos(mu))
            faces.append((torch.tensor(pts, dtype=torch.float32), _shade(normal, light, color)))
    return faces


def apple_faces(
    spec: Mapping[str, Any], azimuth_deg: float, elevation_deg: float, n_wall: int = 56
) -> list[tuple[torch.Tensor, tuple[float, float, float]]]:
    """Quads of one apple: a sphere resting on the paper, red with a yellow blush.

    ``spec`` keys: radius, and optional color (3,) and blush (3,).
    The blush faces a little off the light so the fruit reads as round.
    """
    radius = float(spec["radius"])
    color = tuple(spec.get("color", (0.78, 0.20, 0.12)))
    blush = tuple(spec.get("blush", (0.93, 0.62, 0.18)))
    light = _light_dir(azimuth_deg, elevation_deg)
    warm = _light_dir(azimuth_deg + 40, elevation_deg + 10)
    faces: list[tuple[torch.Tensor, tuple[float, float, float]]] = []
    n = n_wall
    for i in range(n):
        u0, u1 = math.pi * i / n, math.pi * (i + 1) / n
        for j in range(n * 2):
            v0, v1 = 2 * math.pi * j / (n * 2), 2 * math.pi * (j + 1) / (n * 2)
            pts = []
            normals = []
            for u, v in ((u0, v0), (u0, v1), (u1, v1), (u1, v0)):
                st, ct = math.sin(u), math.cos(u)
                normal = (st * math.cos(v), st * math.sin(v), ct)
                pts.append((radius * normal[0], radius * normal[1], radius * (normal[2] + 1.0)))
                normals.append(normal)
            mid = tuple(sum(p[k] for p in normals) / 4 for k in range(3))
            nd = light.new_tensor(mid)
            nd = nd / nd.norm().clamp(min=1e-6)
            mix = float((nd * warm).sum().clamp(0, 1)) ** 1.4
            mixed = tuple((1 - mix) * a + mix * b for a, b in zip(color, blush))
            faces.append((torch.tensor(pts, dtype=torch.float32), _shade(mid, light, mixed)))
    return faces


def _stem_faces(top, height: float, radius: float, color, light: torch.Tensor, n: int = 12):
    x, y, z = (float(v) for v in top)
    faces = []
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        pts = [
            (x + radius * c0, y + radius * s0, z),
            (x + radius * c1, y + radius * s1, z),
            (x + radius * c1 * 0.45, y + radius * s1 * 0.45, z + height),
            (x + radius * c0 * 0.45, y + radius * s0 * 0.45, z + height),
        ]
        faces.append((torch.tensor(pts, dtype=torch.float32), _shade((c0, s0, 0.3), light, color)))
    return faces
