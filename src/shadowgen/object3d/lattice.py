"""Smooth free-form deformation: a trilinear displacement lattice over the object's bounds.

Sederberg and Parry (1986) deform space with a control lattice; we use the simplest smooth
variant, trilinear interpolation of per-node displacements, which is continuous everywhere, so
points that touch stay touching (no detached material can appear).

Contract
--------
``LatticeBox.around(means, opacities, opacity_threshold, margin)``: axis-aligned box around the
opaque Gaussians, grown by ``margin``, with its floor at z = 0 (the paper).
``Lattice(box, resolution, max_displacement, pin_floor)``: displacement field ``D`` of shape
(nz, ny, nx, 3), all zero at start (identity warp). ``pin_floor`` zeroes the bottom layer of
nodes (z = 0), so the object's base neither lifts nor slides and its contact point is fixed.
``warp(points) -> (moved (N, 3), jacobian (N, 3, 3))``: x + d(x) and I + dd/dx; points outside
the box use the nearest boundary value (zero derivative across that face).
``warp_gaussians(g) -> (ActivatedGaussians, covariances)``: centres moved, covariances J S J^T.
``project_()``: in place, caps each node's displacement norm at ``max_displacement`` and re-pins
the floor. ``smoothness()``: mean squared discrete Laplacian over interior nodes (zero for any
affine field, so uniform stretches are free and only bending costs). ``magnitude()``: mean
squared node displacement.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import torch

from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.shadow import covariances


@dataclass(frozen=True)
class LatticeBox:
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]

    @staticmethod
    @torch.no_grad()
    def around(means: torch.Tensor, opacities: torch.Tensor, opacity_threshold: float, margin: float) -> "LatticeBox":
        pts = means[opacities > opacity_threshold]
        lo = (pts.min(0).values - margin).tolist()
        hi = (pts.max(0).values + margin).tolist()
        return LatticeBox((lo[0], lo[1], 0.0), (hi[0], hi[1], hi[2]))


class Lattice:
    def __init__(self, box: LatticeBox, resolution: Sequence[int], max_displacement: float, pin_floor: bool,
                 device: torch.device | str):
        self.box = box
        self.n = tuple(int(r) for r in resolution)  # (nx, ny, nz), each >= 2
        if min(self.n) < 2:
            raise ValueError("lattice resolution must be at least 2 per axis")
        self.max_displacement = float(max_displacement)
        self.pin_floor = pin_floor
        self.lo = torch.tensor(box.lo, device=device)
        self.size = torch.tensor(box.hi, device=device) - self.lo
        nx, ny, nz = self.n
        self.D = torch.nn.Parameter(torch.zeros(nz, ny, nx, 3, device=device))

    # ------------------------------------------------------------------ warp
    def warp(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = torch.tensor(self.n, device=points.device, dtype=points.dtype)
        u = ((points - self.lo) / self.size * (n - 1))
        inside = (u >= 0) & (u <= n - 1)
        u = torch.minimum(u.clamp(min=0), n - 1)
        i0 = torch.minimum(u.floor(), n - 2).long()
        f = u - i0
        cell = self.size / (n - 1)
        value = torch.zeros_like(points)
        grad = torch.zeros(len(points), 3, 3, device=points.device, dtype=points.dtype)  # grad[:, c, a] = dd_c/dx_a
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    corner = self.D[i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dx]  # (N, 3)
                    off = (dx, dy, dz)
                    w = [f[:, a] if off[a] else 1 - f[:, a] for a in range(3)]
                    value = value + (w[0] * w[1] * w[2])[:, None] * corner
                    for a in range(3):
                        dw = (1.0 if off[a] else -1.0) * w[(a + 1) % 3] * w[(a + 2) % 3]
                        grad[:, :, a] = grad[:, :, a] + (dw / cell[a])[:, None] * corner
        grad = grad * inside[:, None, :]  # clamped axes have no derivative
        eye = torch.eye(3, device=points.device, dtype=points.dtype)
        return points + value, eye + grad

    def warp_gaussians(self, g: ActivatedGaussians) -> tuple[ActivatedGaussians, torch.Tensor]:
        moved, J = self.warp(g.means)
        return replace(g, means=moved), J @ covariances(g) @ J.transpose(-1, -2)

    # ------------------------------------------------------------- constraints
    @torch.no_grad()
    def project_(self) -> None:
        norm = self.D.norm(dim=-1, keepdim=True)
        self.D.mul_(torch.clamp(self.max_displacement / norm.clamp_min(1e-12), max=1.0))
        if self.pin_floor:
            self.D[0].zero_()

    def smoothness(self) -> torch.Tensor:
        d = self.D.permute(3, 0, 1, 2)[None]  # (1, 3, nz, ny, nx)
        lap = (d[..., 2:, 1:-1, 1:-1] + d[..., :-2, 1:-1, 1:-1] + d[..., 1:-1, 2:, 1:-1] + d[..., 1:-1, :-2, 1:-1]
               + d[..., 1:-1, 1:-1, 2:] + d[..., 1:-1, 1:-1, :-2] - 6 * d[..., 1:-1, 1:-1, 1:-1])
        return lap.pow(2).sum(1).mean() if lap.numel() else d.new_zeros(())

    def magnitude(self) -> torch.Tensor:
        return self.D.pow(2).sum(-1).mean()

    def state(self) -> dict:
        return {"box_lo": list(self.box.lo), "box_hi": list(self.box.hi), "resolution": list(self.n),
                "displacement": self.D.detach().cpu()}

