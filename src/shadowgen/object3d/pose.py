"""Object pose on the paper: ground-contact centre and rotation about the vertical axis.

Contract
--------
``contact_center(params, opacity_threshold, band) -> (x, y)``: mean xy of the opaque Gaussians
whose lower extent (z - 2 * largest std, as in ``ground.ground_offset``) lies within ``band`` of
the paper; the object must already rest on z = 0.
``rotate_about_z(g, yaw_deg, center_xy) -> ActivatedGaussians``: the object turned
counter-clockwise seen from above (+x towards +y) about the vertical line through ``center_xy``;
differentiable, opacities and colours unchanged.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Mapping, Sequence

import torch

from shadowgen.object3d.gaussians import ActivatedGaussians


@torch.no_grad()
def contact_center(params: Mapping[str, torch.Tensor], opacity_threshold: float, band: float) -> tuple[float, float]:
    opaque = torch.sigmoid(params["opacities"]) > opacity_threshold
    bottom = params["means"][:, 2] - 2.0 * torch.exp(params["scales"]).max(dim=-1).values
    near = opaque & (bottom <= band)
    if not bool(near.any()):
        raise ValueError(f"no opaque Gaussian within {band} of the paper; is the object grounded?")
    xy = params["means"][near, :2].mean(0)
    return float(xy[0]), float(xy[1])


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions, broadcasting."""
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    w = aw * bw - (av * bv).sum(-1, keepdim=True)
    v = aw * bv + bw * av + torch.linalg.cross(av.expand_as(bv), bv, dim=-1)
    return torch.cat([w, v], dim=-1)


def rotate_points_about_z(points: torch.Tensor, yaw_deg: float, center_xy: Sequence[float]) -> torch.Tensor:
    """Counter-clockwise about the vertical through ``center_xy``, seen from above."""
    th = math.radians(yaw_deg)
    c, s = math.cos(th), math.sin(th)
    rot = points.new_tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pivot = points.new_tensor([float(center_xy[0]), float(center_xy[1]), 0.0])
    return (points - pivot) @ rot.T + pivot


def rotate_about_z(g: ActivatedGaussians, yaw_deg: float, center_xy: Sequence[float]) -> ActivatedGaussians:
    th = math.radians(yaw_deg)
    dev = g.means.device
    qz = torch.tensor([math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)], device=dev)
    return replace(g, means=rotate_points_about_z(g.means, yaw_deg, center_xy), quats=quat_multiply(qz, g.quats))

