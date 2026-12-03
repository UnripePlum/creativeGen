"""Code-built solids resting on the paper (z = 0), sampled as dense point sets.

Contract
--------
A :class:`Solid` answers ``inside(points (N, 3)) -> bool (N,)`` and ``bounds() -> (lo, hi)``.
``sample_points(solid, spacing)`` returns the centres of a regular grid of pitch ``spacing``
(world units) that lie inside the solid, shape (N, 3), float32, on CPU.
``build_solid(spec)`` turns a config mapping ``{kind: <name>, ...params}`` into a solid.
Kinds ``sphere``, ``cylinder``, ``torus``, ``cone``, ``mug`` and ``bottle`` stand centred on
x = y = 0. Kinds ``box`` and ``boxes`` are axis-aligned and placed by ``origin`` (minimum
corner) and ``size``. A mug's handle sits on its +y side (so its silhouette shows in a shadow
cast along x). All sizes come from the spec.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

import torch

Bounds = tuple[tuple[float, float, float], tuple[float, float, float]]


class Solid(Protocol):
    def inside(self, p: torch.Tensor) -> torch.Tensor: ...

    def bounds(self) -> Bounds: ...


# --------------------------------------------------------------------------- primitives


@dataclass(frozen=True)
class Sphere:
    radius: float
    center: tuple[float, float, float]

    def inside(self, p: torch.Tensor) -> torch.Tensor:
        c = p.new_tensor(self.center)
        return ((p - c) ** 2).sum(-1) <= self.radius**2

    def bounds(self) -> Bounds:
        r, (x, y, z) = self.radius, self.center
        return (x - r, y - r, z - r), (x + r, y + r, z + r)


@dataclass(frozen=True)
class Frustum:
    """Upright truncated cone around the z axis through (cx, cy); a cylinder when radii match,
    a cone when ``radius_top`` is 0."""
    radius_bottom: float
    radius_top: float
    height: float
    z0: float
    cxy: tuple[float, float] = (0.0, 0.0)

    def inside(self, p: torch.Tensor) -> torch.Tensor:
        t = (p[:, 2] - self.z0) / self.height
        r = self.radius_bottom + (self.radius_top - self.radius_bottom) * t.clamp(0, 1)
        d2 = (p[:, 0] - self.cxy[0]) ** 2 + (p[:, 1] - self.cxy[1]) ** 2
        return (t >= 0) & (t <= 1) & (d2 <= r**2)

    def bounds(self) -> Bounds:
        r = max(self.radius_bottom, self.radius_top)
        x, y = self.cxy
        return (x - r, y - r, self.z0), (x + r, y + r, self.z0 + self.height)


@dataclass(frozen=True)
class Torus:
    major_radius: float
    minor_radius: float
    center: tuple[float, float, float]
    axis: tuple[float, float, float]  # normal of the ring plane (normalised here)

    def inside(self, p: torch.Tensor) -> torch.Tensor:
        a = p.new_tensor(self.axis)
        a = a / a.norm()
        q = p - p.new_tensor(self.center)
        axial = q @ a
        radial = (q - axial[:, None] * a).norm(dim=-1)
        return (radial - self.major_radius) ** 2 + axial**2 <= self.minor_radius**2

    def bounds(self) -> Bounds:
        r = self.major_radius + self.minor_radius
        x, y, z = self.center
        return (x - r, y - r, z - r), (x + r, y + r, z + r)


@dataclass(frozen=True)
class Box:
    """Axis-aligned box. ``origin`` is the minimum corner, ``size`` is positive extents."""

    origin: tuple[float, float, float]
    size: tuple[float, float, float]

    def inside(self, p: torch.Tensor) -> torch.Tensor:
        lo = p.new_tensor(self.origin)
        hi = lo + p.new_tensor(self.size)
        return ((p >= lo) & (p <= hi)).all(dim=-1)

    def bounds(self) -> Bounds:
        x, y, z = self.origin
        sx, sy, sz = self.size
        return (x, y, z), (x + sx, y + sy, z + sz)


@dataclass(frozen=True)
class Union:
    parts: tuple[Any, ...]

    def inside(self, p: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
        for s in self.parts:
            out |= s.inside(p)
        return out

    def bounds(self) -> Bounds:
        bs = [s.bounds() for s in self.parts]
        lo = tuple(min(b[0][k] for b in bs) for k in range(3))
        hi = tuple(max(b[1][k] for b in bs) for k in range(3))
        return lo, hi  # type: ignore[return-value]


# --------------------------------------------------------------------------- sampling


def sample_points(solid: Solid, spacing: float, chunk: int = 2_000_000) -> torch.Tensor:
    """Grid-cell centres of pitch ``spacing`` inside ``solid``: (N, 3) float32."""
    lo, hi = solid.bounds()
    axes = [
        torch.arange(lo[k] + spacing / 2, hi[k], spacing, dtype=torch.float32) for k in range(3)
    ]
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1)
    kept = [c[solid.inside(c)] for c in grid.split(chunk)]
    return torch.cat(kept, dim=0)


# --------------------------------------------------------------------------- builders


def _sphere(s: Mapping[str, Any]) -> Solid:
    r = float(s["radius"])
    return Sphere(r, (0.0, 0.0, r))


def _cylinder(s: Mapping[str, Any]) -> Solid:
    r = float(s["radius"])
    return Frustum(r, r, float(s["height"]), 0.0)


def _cone(s: Mapping[str, Any]) -> Solid:
    return Frustum(float(s["radius_bottom"]), float(s.get("radius_top", 0.0)), float(s["height"]), 0.0)


def _torus(s: Mapping[str, Any]) -> Solid:
    """Ring lying flat on the paper."""
    r = float(s["minor_radius"])
    return Torus(float(s["major_radius"]), r, (0.0, 0.0, r), (0.0, 0.0, 1.0))


def _mug(s: Mapping[str, Any]) -> Solid:
    """Cylinder body plus a torus handle in the y-z plane on the +y side."""
    rb, h = float(s["radius"]), float(s["height"])
    handle = Torus(
        float(s["handle_major_radius"]),
        float(s["handle_minor_radius"]),
        (0.0, rb, h * float(s["handle_height_frac"])),
        (1.0, 0.0, 0.0),
    )
    return Union((Frustum(rb, rb, h, 0.0), handle))


def _box_from(s: Mapping[str, Any]) -> Box:
    origin = tuple(float(v) for v in s["origin"])
    size = tuple(float(v) for v in s["size"])
    if len(origin) != 3 or len(size) != 3 or any(v <= 0 for v in size):
        raise ValueError(f"box needs origin (x, y, z) and a positive size, got {s['origin']}, {s['size']}")
    return Box(origin, size)  # type: ignore[arg-type]


def _box(s: Mapping[str, Any]) -> Solid:
    return _box_from(s)


def _boxes(s: Mapping[str, Any]) -> Solid:
    parts = s["parts"]
    if len(parts) == 0:
        raise ValueError("boxes.parts is empty")
    return Union(tuple(_box_from(p) for p in parts))


def _bottle(s: Mapping[str, Any]) -> Solid:
    rb, hb = float(s["body_radius"]), float(s["body_height"])
    rn, hs, hn = float(s["neck_radius"]), float(s["shoulder_height"]), float(s["neck_height"])
    return Union(
        (
            Frustum(rb, rb, hb, 0.0),
            Frustum(rb, rn, hs, hb),
            Frustum(rn, rn, hn, hb + hs),
        )
    )


BUILDERS: Mapping[str, Callable[[Mapping[str, Any]], Solid]] = {
    "sphere": _sphere,
    "cylinder": _cylinder,
    "cone": _cone,
    "torus": _torus,
    "mug": _mug,
    "bottle": _bottle,
    "box": _box,
    "boxes": _boxes,
}


def build_solid(spec: Mapping[str, Any]) -> Solid:
    kind = spec["kind"]
    if kind not in BUILDERS:
        raise KeyError(f"unknown solid kind {kind!r}; known: {sorted(BUILDERS)}")
    return BUILDERS[kind](spec)


def solid_height(solid: Solid) -> float:
    return solid.bounds()[1][2]


__all__: Sequence[str] = [
    "Solid", "Sphere", "Frustum", "Torus", "Box", "Union", "sample_points", "build_solid", "solid_height",
]
