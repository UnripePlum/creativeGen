"""Target masks in paper space: shape programs from the config, or a mask the pipeline itself
drew (``mask_file``: the erased body of a generated drawing, never an outside image).

Contract
--------
``target_mask(spec, canvas, light, current_shadow, contact_xy) -> Tensor (1, H, W)`` in {0, 1}.
Shapes are written in shadow-aligned coordinates around the object's ground-contact point:
``u`` along the direction the shadow falls, ``v`` 90 degrees counter-clockwise from it, both in
world units, so a program keeps its meaning if the light azimuth changes. Kinds:
  * ``current``: the binarised current shadow (sanity target: nothing should need to move);
  * ``warped_current``: the binarised current shadow scaled by ``along`` in u and ``across``
    in v about a pivot on the u axis: the contact point (``pivot: contact``) or the shadow's
    rear edge, its smallest u (``pivot: rear``), which keeps the base and moves the tip;
  * ``ellipses``: union of ``items``, each ``{center_uv: [u, v], axes: [a_u, b_v], angle_deg}``
    (rotation counter-clockwise from +u).
  * ``mask_file``: a {0, 1} PNG at ``path`` (absolute) covering a square of side ``extent``
    world units centred on the contact point, turned by ``rotate_deg`` about the contact point
    (counter-clockwise seen from above is negative here: the mask is sampled at points turned by
    ``+rotate_deg``, so a family entry posed with yaw Y and light azimuth A matches this object
    unposed under light azimuth A - Y when ``rotate_deg`` = Y);
``threshold`` binarises ``current_shadow`` for the first two kinds; their optional ``add`` list of
ellipse items is unioned on top (e.g. one rounded bump on the side of the current shadow).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from shadowgen.scene.types import DirectionalLight, PaperCanvas


def paper_grid(canvas: PaperCanvas, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """World x, y of every pixel centre, each (H, W), following the shared raster convention."""
    n, e = canvas.size_px, canvas.extent
    cx, cy = canvas.center_xy
    idx = torch.arange(n, device=device, dtype=torch.float32) + 0.5
    x = cx - e / 2 + idx * e / n
    y = cy + e / 2 - idx * e / n
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return xx, yy


def shadow_axes(light: DirectionalLight) -> tuple[tuple[float, float], tuple[float, float]]:
    """Unit vectors (u, v): u = direction the shadow falls (away from the light), v = u turned +90."""
    a = math.radians(light.azimuth_deg)
    u = (-math.cos(a), -math.sin(a))
    return u, (-u[1], u[0])


def to_uv(xx: torch.Tensor, yy: torch.Tensor, light: DirectionalLight, origin: Sequence[float]):
    (ux, uy), (vx, vy) = shadow_axes(light)
    dx, dy = xx - origin[0], yy - origin[1]
    return dx * ux + dy * uy, dx * vx + dy * vy


def from_uv(u: torch.Tensor, v: torch.Tensor, light: DirectionalLight, origin: Sequence[float]):
    (ux, uy), (vx, vy) = shadow_axes(light)
    return origin[0] + u * ux + v * vx, origin[1] + u * uy + v * vy


def _ellipses(items: Sequence[Mapping[str, Any]], u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros_like(u, dtype=torch.bool)
    for it in items:
        cu, cv = (float(c) for c in it["center_uv"])
        a, b = (float(r) for r in it["axes"])
        th = math.radians(float(it["angle_deg"]))
        du, dv = u - cu, v - cv
        p = du * math.cos(th) + dv * math.sin(th)
        q = -du * math.sin(th) + dv * math.cos(th)
        mask |= (p / a) ** 2 + (q / b) ** 2 <= 1.0
    return mask


def _sample(mask: torch.Tensor, canvas: PaperCanvas, xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Nearest-pixel lookup of a (1, H, W) paper mask at world points; outside the canvas is 0."""
    half = canvas.extent / 2
    gx = (xs - canvas.center_xy[0]) / half
    gy = (canvas.center_xy[1] - ys) / half
    grid = torch.stack([gx, gy], dim=-1)[None]
    return F.grid_sample(mask[None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[0]


def _mask_file(spec: Mapping[str, Any], canvas: PaperCanvas, contact_xy: Sequence[float],
               device: torch.device | str) -> torch.Tensor:
    with Image.open(spec["path"]) as im:
        src = torch.from_numpy(np.asarray(im.convert("L"), dtype=np.float32) / 255.0).to(device)[None]
    source = PaperCanvas(src.shape[-1], float(spec["extent"]), (float(contact_xy[0]), float(contact_xy[1])))
    xx, yy = paper_grid(canvas, device)
    th = math.radians(float(spec["rotate_deg"]))
    dx, dy = xx - contact_xy[0], yy - contact_xy[1]
    xs = contact_xy[0] + dx * math.cos(th) - dy * math.sin(th)
    ys = contact_xy[1] + dx * math.sin(th) + dy * math.cos(th)
    return (_sample((src > 0.5).float(), source, xs, ys) > 0.5).float()


def target_mask(spec: Mapping[str, Any], canvas: PaperCanvas, light: DirectionalLight,
                current_shadow: torch.Tensor, contact_xy: Sequence[float]) -> torch.Tensor:
    device = current_shadow.device
    kind = spec["kind"]
    if kind == "mask_file":
        return _mask_file(spec, canvas, contact_xy, device)
    if kind == "ellipses":
        xx, yy = paper_grid(canvas, device)
        u, v = to_uv(xx, yy, light, contact_xy)
        return _ellipses(spec["items"], u, v).float()[None]
    current = (current_shadow > float(spec["threshold"])).float()
    xx, yy = paper_grid(canvas, device)
    u, v = to_uv(xx, yy, light, contact_xy)
    if kind == "current":
        base = current
    elif kind == "warped_current":
        u0 = {"contact": 0.0, "rear": float(u[current[0] > 0.5].min())}[spec["pivot"]]
        xs, ys = from_uv(u0 + (u - u0) / float(spec["along"]), v / float(spec["across"]), light, contact_xy)
        base = (_sample(current, canvas, xs, ys) > 0.5).float()
    else:
        raise ValueError(f"unknown target kind {kind!r}")
    if spec.get("add"):
        base = torch.maximum(base, _ellipses(spec["add"], u, v).float()[None])
    return base
