"""One pupil on a shadow that is already an animal.

The shadow supplies the body, the head, and the beak. This module adds only the
pupil a shadow cannot make. It does not invent a head on a limb.

Contract
--------
``EyeOnHead`` holds the knobs, as fractions of the distance from the footprint
centroid to the far tip of the visible shadow.
``place_eye(visible, footprint, spec) -> bool (H, W)``: the pupil sits on the
far head, back from the tip, inside the visible shadow and off the footprint.
``place_square(visible, spec) -> bool (H, W)``: a square pupil at a chosen
fraction of the visible-shadow box, for a head that is not the far tip.
An empty visible shadow returns an empty mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EyeOnHead:
    back_frac: float
    radius_frac: float
    snap_frac: float


@dataclass(frozen=True)
class SquareOnShadow:
    """A square pupil. ``(x_frac, y_frac)`` is its centre inside the visible-shadow
    bounding box, ``(0, 0)`` at the top-left. ``half_frac`` is the half-side divided
    by the shorter side of that box."""

    x_frac: float
    y_frac: float
    half_frac: float


def place_square(visible: torch.Tensor, spec: SquareOnShadow) -> torch.Tensor:
    """Bool mask, same shape as ``visible``. Clipped to the visible shadow.

    An empty shadow returns an empty mask. Fractions outside [0, 1], or a
    non-positive ``half_frac``, raise ``ValueError``.
    """
    if visible.ndim != 2:
        raise ValueError("visible must be a 2D bool mask")
    if not 0.0 <= spec.x_frac <= 1.0 or not 0.0 <= spec.y_frac <= 1.0 or spec.half_frac <= 0:
        raise ValueError("x_frac and y_frac must lie in [0, 1] and half_frac must be > 0")
    ink = torch.zeros_like(visible)
    ys, xs = torch.where(visible)
    if ys.numel() == 0:
        return ink
    y0, y1 = float(ys.min()), float(ys.max())
    x0, x1 = float(xs.min()), float(xs.max())
    short = max(min(y1 - y0, x1 - x0), 1.0)
    half = spec.half_frac * short
    cy = y0 + spec.y_frac * (y1 - y0)
    cx = x0 + spec.x_frac * (x1 - x0)
    yy = torch.arange(visible.shape[0], device=visible.device)[:, None]
    xx = torch.arange(visible.shape[1], device=visible.device)[None, :]
    square = ((yy - cy).abs() <= half) & ((xx - cx).abs() <= half)
    return square & visible


def place_eye(visible: torch.Tensor, footprint: torch.Tensor, spec: EyeOnHead) -> torch.Tensor:
    """Bool mask, same shape as ``visible``."""
    if visible.ndim != 2 or visible.shape != footprint.shape:
        raise ValueError("visible and footprint must be bool masks of the same shape")
    ink = torch.zeros_like(visible)
    on = visible & ~footprint
    ys, xs = torch.where(on)
    if ys.numel() < 8:
        return ink
    foot = torch.where(footprint)
    if foot[0].numel() == 0:
        cy = ys.float().mean()
        cx = xs.float().mean()
    else:
        cy = foot[0].float().mean()
        cx = foot[1].float().mean()
    dist = (ys.float() - cy) ** 2 + (xs.float() - cx) ** 2
    tip = int(torch.argmax(dist))
    reach = float(dist[tip].sqrt())
    if reach < 1:
        return ink
    ty, tx = ys[tip].float(), xs[tip].float()
    direction = torch.stack((cy - ty, cx - tx))
    direction = direction / direction.norm()
    back = spec.back_frac * reach
    ey = ty + direction[0] * back
    ex = tx + direction[1] * back
    snap = spec.snap_frac * reach
    near = on & ((torch.arange(on.shape[0])[:, None] - ey) ** 2
                 + (torch.arange(on.shape[1])[None, :] - ex) ** 2 <= snap ** 2)
    nys, nxs = torch.where(near)
    if nys.numel() == 0:
        return ink
    ey = nys.float().mean()
    ex = nxs.float().mean()
    radius = spec.radius_frac * reach
    pupil = ((torch.arange(on.shape[0])[:, None] - ey) ** 2
             + (torch.arange(on.shape[1])[None, :] - ex) ** 2 <= radius ** 2)
    return pupil & on
