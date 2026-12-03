"""An object made for a hole: the erased body of a drawing becomes the shadow an object must cast.

The drawing comes first. Its body region R (a mask in the drawing's pixel frame) is laid on the
paper with its long axis along the shadow, one end at the object's ground-contact point. Lit from
azimuth 180 (shadow towards world +x) at elevation e, a point (x, y, z) casts its shadow at
(x + z cot e, y). So a vertical sheet facing the light whose outline is R squeezed by tan e along
the shadow axis casts exactly R: the starting object. Score distillation then turns it into the
prompted object while a shadow term keeps its shadow on R.

Coordinates
-----------
Drawing pixels p = (col, row). ``a`` is R's principal axis (unit, pixel units), oriented so the
contact end is ``anchor`` ("bottom": the end lower in the drawing; "top"); ``b = (a_row, -a_col)``.
With ``t0`` = min over R of (p - c).a (c = R's centroid) and ``k`` world units per pixel:
    x = ((p - c).a - t0) k        (along the shadow; contact at x = 0)
    y = ((p - c).b) k
The map is a rotation and uniform scale (no mirror), so it is a ``match.fit.Transform``.

Contract
--------
``layout(region, spec) -> Layout``: axis, scale ``k`` and elevation, chosen so the sheet is at most
``spec.width`` wide and ``spec.max_height`` tall (the elevation is lowered from
``spec.elevation_deg`` only when the height cap needs it, not below ``spec.min_elevation_deg``).
``world_of_pixels(layout, cols, rows) -> (x, y)`` and ``pixels_of_world(layout, x, y) -> (cols, rows)``.
``canvas(layout, size_px, margin) -> PaperCanvas`` around the whole shadow and the sheet's base.
``target_on(layout, region, canvas) -> (1, H, W)`` R drawn on that canvas ({0, 1}).
``transform(layout, draft_px, canvas) -> Transform`` from the drawing's normalised frame to the
canvas's (the ``match.fit`` convention), for ``match.assemble_match``.
``front_silhouette(layout, region, size_px) -> (3, size, size)`` the sheet seen from the light: the
starting object's outline, dark on white (used only for scoring object prompts).
``init_sheet(layout, region, spec, generator, device) -> ParameterDict``: ``spec.num_points``
Gaussians sampled in the sheet (thickness ``spec.thickness_frac`` x width, extending towards the
light from x = 0), with ``scale``, ``opacity``, ``color``, ``color_jitter`` as in ``init_ellipsoid``.
``bounds(layout, spec) -> dict`` the ``bounds`` section for training (cylinder around the sheet).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from shadowgen.match.fit import Transform
from shadowgen.object3d.gaussians import GAUSSIAN_KEYS
from shadowgen.scene.types import DirectionalLight, PaperCanvas


@dataclass(frozen=True)
class CutoutSpec:
    anchor: str                 # "bottom" | "top": which end of the body the object stands at
    width: float                # max sheet width (world units)
    max_height: float           # max sheet height (world units)
    elevation_deg: float        # preferred light elevation
    min_elevation_deg: float
    thickness_frac: float       # sheet thickness / sheet width
    num_points: int
    scale: float
    opacity: float
    color: tuple[float, float, float]
    color_jitter: float
    bounds_margin: float        # extra room around the sheet for the training bounds

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "CutoutSpec":
        return cls(**{k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in m.items()
                      if k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class Layout:
    center: tuple[float, float]   # centroid c of R (pixels)
    axis: tuple[float, float]     # a (pixels, unit)
    t0: float                     # min (p - c).a over R
    length_px: float              # extent of R along a
    v_range: tuple[float, float]  # min, max of (p - c).b over R
    k: float                      # world units per pixel
    elevation_deg: float
    thickness: float              # world units

    @property
    def light(self) -> DirectionalLight:
        return DirectionalLight(180.0, self.elevation_deg)

    @property
    def height(self) -> float:
        return self.length_px * self.k * math.tan(math.radians(self.elevation_deg))


def _pixels(region: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = region.nonzero(as_tuple=True)
    return cols.float(), rows.float()


def layout(region: torch.Tensor, spec: CutoutSpec) -> Layout:
    cols, rows = _pixels(region)
    if cols.numel() < 3:
        raise ValueError("body region is empty")
    c = torch.stack([cols.mean(), rows.mean()])
    d = torch.stack([cols, rows], dim=1) - c
    _, vecs = torch.linalg.eigh(d.T @ d / len(d))
    a = vecs[:, -1]
    # the contact end is at min (p - c).a; for "bottom" that end must be lower (larger row)
    if (spec.anchor == "bottom") == bool(a[1] > 0):
        a = -a
    if spec.anchor not in ("bottom", "top"):
        raise ValueError(f"unknown anchor {spec.anchor!r}")
    b = torch.stack([a[1], -a[0]])
    t, v = d @ a, d @ b
    length, width_px = float(t.max() - t.min()) + 1.0, float(v.max() - v.min()) + 1.0
    e = math.radians(spec.elevation_deg)
    k = spec.width / width_px
    if length * k * math.tan(e) > spec.max_height:
        e_cap = math.atan(spec.max_height / (length * k))
        e = max(e_cap, math.radians(spec.min_elevation_deg))
        k = min(k, spec.max_height / (length * math.tan(e)))
    return Layout(center=(float(c[0]), float(c[1])), axis=(float(a[0]), float(a[1])), t0=float(t.min()),
                  length_px=length, v_range=(float(v.min()), float(v.max())), k=k,
                  elevation_deg=math.degrees(e), thickness=spec.thickness_frac * width_px * k)


def world_of_pixels(lay: Layout, cols: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    (cx, cy), (ac, ar) = lay.center, lay.axis
    dc, dr = cols - cx, rows - cy
    return ((dc * ac + dr * ar) - lay.t0) * lay.k, (dc * ar - dr * ac) * lay.k


def pixels_of_world(lay: Layout, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    (cx, cy), (ac, ar) = lay.center, lay.axis
    t, v = x / lay.k + lay.t0, y / lay.k
    return cx + t * ac + v * ar, cy + t * ar - v * ac


def canvas(lay: Layout, size_px: int, margin: float) -> PaperCanvas:
    x0, x1 = -lay.thickness, lay.length_px * lay.k
    y0, y1 = lay.v_range[0] * lay.k, lay.v_range[1] * lay.k
    side = (1 + 2 * margin) * max(x1 - x0, y1 - y0)
    return PaperCanvas(int(size_px), side, ((x0 + x1) / 2, (y0 + y1) / 2))


def _paper_xy(cv: PaperCanvas, device) -> tuple[torch.Tensor, torch.Tensor]:
    n, e = cv.size_px, cv.extent
    idx = torch.arange(n, device=device, dtype=torch.float32) + 0.5
    x = cv.center_xy[0] - e / 2 + idx * e / n
    y = cv.center_xy[1] + e / 2 - idx * e / n
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return xx, yy


def target_on(lay: Layout, region: torch.Tensor, cv: PaperCanvas) -> torch.Tensor:
    xx, yy = _paper_xy(cv, region.device)
    cols, rows = pixels_of_world(lay, xx, yy)
    h, w = region.shape
    grid = torch.stack([(cols + 0.5) / w * 2 - 1, (rows + 0.5) / h * 2 - 1], dim=-1)[None]
    out = F.grid_sample(region.float()[None, None], grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return (out[0] > 0.5).float()


def transform(lay: Layout, draft_px: int, cv: PaperCanvas) -> Transform:
    """Draft-normalised p_n (pixel = (p_n + 1) H / 2 - 0.5) -> canvas-normalised q (x right, y down)."""
    ac, ar = lay.axis
    s = lay.k * draft_px / cv.extent
    theta = math.atan2(-ar, ac)
    centre = torch.tensor([(draft_px - 1) / 2.0])
    x, y = world_of_pixels(lay, centre, centre)
    tx = 2 * (float(x) - cv.center_xy[0]) / cv.extent
    ty = -2 * (float(y) - cv.center_xy[1]) / cv.extent
    return Transform(theta=theta, scale=s, tx=tx, ty=ty, mirror=False)


def front_silhouette(lay: Layout, region: torch.Tensor, size_px: int) -> torch.Tensor:
    """Seen from the light: horizontal = y, vertical = height z = x tan e (up), dark on white."""
    cols, rows = _pixels(region)
    x, y = world_of_pixels(lay, cols, rows)
    z = x * math.tan(math.radians(lay.elevation_deg))
    side = 1.2 * max(float(y.max() - y.min()), float(z.max()))
    u = ((y - (y.max() + y.min()) / 2) / side + 0.5) * size_px
    w = (1 - (z / side + 0.1)) * size_px
    img = torch.ones(1, size_px, size_px)
    ui, wi = u.long().clamp(0, size_px - 1), w.long().clamp(0, size_px - 1)
    img[0, wi, ui] = 0.0
    img = -F.max_pool2d(-img[None], 3, 1, 1)[0]   # close the pixel gaps of the squeeze
    return img.repeat(3, 1, 1)


def init_sheet(lay: Layout, region: torch.Tensor, spec: CutoutSpec, generator: torch.Generator,
               device: str) -> torch.nn.ParameterDict:
    cols, rows = _pixels(region)
    pick = torch.randint(len(cols), (spec.num_points,), generator=generator)
    jitter = torch.rand(spec.num_points, 2, generator=generator) - 0.5
    x, y = world_of_pixels(lay, cols[pick] + jitter[:, 0], rows[pick] + jitter[:, 1])
    z = x.clamp_min(0) * math.tan(math.radians(lay.elevation_deg))
    depth = -lay.thickness * torch.rand(spec.num_points, generator=generator)
    means = torch.stack([depth, y, z], dim=1)
    n = spec.num_points
    color = (torch.tensor(spec.color).expand(n, 3) + spec.color_jitter * torch.randn(n, 3, generator=generator))
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    raw = {"means": means, "scales": torch.full((n, 3), spec.scale).log(), "quats": quats,
           "opacities": torch.logit(torch.full((n,), spec.opacity)), "colors": torch.logit(color.clamp(1e-3, 1 - 1e-3))}
    return torch.nn.ParameterDict({key: torch.nn.Parameter(raw[key].to(device)) for key in GAUSSIAN_KEYS})


def bounds(lay: Layout, spec: CutoutSpec, outside_opacity: float, max_scale: float) -> dict[str, Any]:
    y0, y1 = lay.v_range[0] * lay.k, lay.v_range[1] * lay.k
    half = max(abs(y0), abs(y1), lay.thickness)
    return {"center_xy": [-lay.thickness / 2, 0.0], "radius": half + spec.bounds_margin,
            "z_min": -0.02, "z_max": lay.height + spec.bounds_margin,
            "outside_opacity": outside_opacity, "max_scale": max_scale}
