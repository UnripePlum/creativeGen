"""Cameras for gsplat (OpenCV convention: x right, y down, z forward; world-to-camera viewmats).

Contract
--------
``CameraBatch`` holds C cameras of one model ("pinhole" or "ortho") and one image size.
``orbit_cameras(az, el, radius, fov, target, size)`` places pinhole cameras on a sphere around
``target`` (azimuth measured in the ground plane from +x towards +y, elevation above the paper)
looking at it, with world +z projecting upwards in the image.
``sample_orbit_cameras(spec, batch, size, generator)`` draws them uniformly from the YAML ranges.
``topdown_ortho_camera(canvas, height)`` looks straight down at the paper so that pixel (i, j)
is exactly the paper point given by the ``shadowgen.scene.types`` raster convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from shadowgen.scene.types import PaperCanvas

WORLD_UP = (0.0, 0.0, 1.0)


@dataclass(frozen=True)
class CameraBatch:
    viewmats: torch.Tensor       # (C, 4, 4) world -> camera
    Ks: torch.Tensor             # (C, 3, 3)
    width: int
    height: int
    model: str                   # "pinhole" | "ortho"
    azimuth_deg: torch.Tensor    # (C,) metadata for view-dependent prompts
    elevation_deg: torch.Tensor  # (C,)

    def to(self, device: str | torch.device) -> "CameraBatch":
        return CameraBatch(self.viewmats.to(device), self.Ks.to(device), self.width, self.height,
                           self.model, self.azimuth_deg, self.elevation_deg)


def look_at_viewmats(eyes: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(C, 3) eye positions -> (C, 4, 4) world-to-camera matrices looking at ``target``."""
    up = torch.tensor(WORLD_UP, dtype=eyes.dtype)
    forward = torch.nn.functional.normalize(target - eyes, dim=-1)
    right = torch.linalg.cross(forward, up.expand_as(forward), dim=-1)
    if bool((right.norm(dim=-1) < 1e-6).any()):
        raise ValueError("look_at is degenerate for a camera straight above or below the target")
    right = torch.nn.functional.normalize(right, dim=-1)
    down = torch.linalg.cross(forward, right, dim=-1)
    rot = torch.stack([right, down, forward], dim=-2)  # rows = camera axes in world coords
    view = torch.eye(4, dtype=eyes.dtype).repeat(len(eyes), 1, 1)
    view[:, :3, :3] = rot
    view[:, :3, 3] = -(rot @ eyes.unsqueeze(-1)).squeeze(-1)
    return view


def pinhole_intrinsics(fov_deg: torch.Tensor, size: int) -> torch.Tensor:
    focal = 0.5 * size / torch.tan(torch.deg2rad(fov_deg) / 2)
    K = torch.zeros(len(fov_deg), 3, 3)
    K[:, 0, 0] = focal
    K[:, 1, 1] = focal
    K[:, 0, 2] = size / 2
    K[:, 1, 2] = size / 2
    K[:, 2, 2] = 1.0
    return K


def orbit_cameras(
    azimuth_deg: torch.Tensor,
    elevation_deg: torch.Tensor,
    radius: torch.Tensor,
    fov_deg: torch.Tensor,
    target: Sequence[float],
    size: int,
) -> CameraBatch:
    az, el = torch.deg2rad(azimuth_deg), torch.deg2rad(elevation_deg)
    tgt = torch.tensor(target, dtype=torch.float32)
    offset = torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], dim=-1)
    eyes = tgt + radius.unsqueeze(-1) * offset
    return CameraBatch(look_at_viewmats(eyes, tgt), pinhole_intrinsics(fov_deg, size), size, size,
                       "pinhole", azimuth_deg, elevation_deg)


def _uniform(lo_hi: Sequence[float], n: int, generator: torch.Generator) -> torch.Tensor:
    lo, hi = float(lo_hi[0]), float(lo_hi[1])
    return lo + (hi - lo) * torch.rand(n, generator=generator)


def sample_orbit_cameras(spec: Mapping[str, Any], batch: int, size: int, generator: torch.Generator) -> CameraBatch:
    """``spec`` keys: azimuth_deg, elevation_deg, radius, fov_deg (each [lo, hi]), target [x, y, z]."""
    return orbit_cameras(
        _uniform(spec["azimuth_deg"], batch, generator),
        _uniform(spec["elevation_deg"], batch, generator),
        _uniform(spec["radius"], batch, generator),
        _uniform(spec["fov_deg"], batch, generator),
        spec["target"],
        size,
    )


def turntable_cameras(spec: Mapping[str, Any], n_views: int, size: int) -> CameraBatch:
    """``spec`` keys: elevation_deg, radius, fov_deg (scalars), target, start_azimuth_deg."""
    az = float(spec["start_azimuth_deg"]) + torch.arange(n_views, dtype=torch.float32) * 360.0 / n_views
    full = lambda v: torch.full((n_views,), float(v))  # noqa: E731
    return orbit_cameras(az, full(spec["elevation_deg"]), full(spec["radius"]), full(spec["fov_deg"]),
                         spec["target"], size)


def perspective_topdown_camera(window: PaperCanvas, height: float) -> CameraBatch:
    """Pinhole above the window centre. z = 0 lands on the same pixels as the orthographic camera."""
    ortho = topdown_ortho_camera(window, height)
    focal = window.size_px * height / window.extent
    k = torch.tensor([[focal, 0.0, window.size_px / 2], [0.0, focal, window.size_px / 2], [0.0, 0.0, 1.0]])
    return CameraBatch(ortho.viewmats, k[None], window.size_px, window.size_px, "pinhole",
                       ortho.azimuth_deg, ortho.elevation_deg)


def topdown_ortho_camera(canvas: PaperCanvas, height: float) -> CameraBatch:
    """Orthographic camera at z = ``height`` looking down (-z); row 0 is +y, column 0 is -x."""
    cx, cy = canvas.center_xy
    rot = torch.tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    eye = torch.tensor([cx, cy, float(height)])
    view = torch.eye(4)
    view[:3, :3] = rot
    view[:3, 3] = -rot @ eye
    px_per_unit = canvas.size_px / canvas.extent
    K = torch.tensor([[px_per_unit, 0.0, canvas.size_px / 2], [0.0, px_per_unit, canvas.size_px / 2], [0.0, 0.0, 1.0]])
    return CameraBatch(view[None], K[None], canvas.size_px, canvas.size_px, "ortho",
                       torch.zeros(1), torch.full((1,), 90.0))


def elevation_cot(elevation_deg: float) -> float:
    return 1.0 / math.tan(math.radians(elevation_deg))
