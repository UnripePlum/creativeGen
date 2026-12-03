"""The finished picture seen at an angle: paper (drawing + cast shadow) and the object standing on it.

The paper image lives on a ``PaperCanvas`` (z = 0). A pinhole on an orbit around the canvas centre
looks down at ``elevation_deg``; every image pixel's ray is intersected with the paper plane and the
paper is sampled there (outside the canvas: blank paper), then the object is rendered with the same
camera and laid on top (it always stands above the paper). Resampling only; nothing is generated.

Contract
--------
``ObliqueSpec(elevation_deg, azimuth_offset_deg, fov_deg, fit, size_px)``.
``view_azimuth(up_xy, spec) -> degrees``: the camera sits on the side opposite ``up_xy`` (the world
direction that should read as "up" on screen), turned by ``azimuth_offset_deg``.
``camera(cv, azimuth_deg, spec) -> CameraBatch``: aimed at the canvas centre, far enough that a
disc of diameter ``fit`` x canvas side fills the field of view.
``paper_through(cam, paper, cv, blank) -> (3, S, S)`` the paper seen by ``cam``.
``oblique_picture(g, paper, cv, up_xy, spec, raster, blank) -> (3, S, S)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from shadowgen.object3d.cameras import CameraBatch, orbit_cameras
from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.render import RasterSettings, render
from shadowgen.scene.types import PaperCanvas


@dataclass(frozen=True)
class ObliqueSpec:
    elevation_deg: float
    azimuth_offset_deg: float
    fov_deg: float
    fit: float
    size_px: int

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "ObliqueSpec":
        return cls(**{k: m[k] for k in cls.__dataclass_fields__})


def view_azimuth(up_xy: Sequence[float], spec: ObliqueSpec) -> float:
    return math.degrees(math.atan2(-float(up_xy[1]), -float(up_xy[0]))) + spec.azimuth_offset_deg


def camera(cv: PaperCanvas, azimuth_deg: float, spec: ObliqueSpec) -> CameraBatch:
    radius = spec.fit * cv.extent / (2 * math.tan(math.radians(spec.fov_deg) / 2))
    return orbit_cameras(torch.tensor([azimuth_deg]), torch.tensor([spec.elevation_deg]), torch.tensor([radius]),
                         torch.tensor([spec.fov_deg]), [cv.center_xy[0], cv.center_xy[1], 0.0], spec.size_px)


def paper_through(cam: CameraBatch, paper: torch.Tensor, cv: PaperCanvas, blank: float) -> torch.Tensor:
    view, K = cam.viewmats[0].to(paper.device), cam.Ks[0].to(paper.device)
    rot, trans = view[:3, :3], view[:3, 3]
    eye = -(rot.T @ trans)
    j = torch.arange(cam.width, device=paper.device, dtype=torch.float32) + 0.5
    i = torch.arange(cam.height, device=paper.device, dtype=torch.float32) + 0.5
    ii, jj = torch.meshgrid(i, j, indexing="ij")
    rays = torch.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], torch.ones_like(ii)], dim=-1)
    dirs = rays @ rot                                        # camera -> world (rows of rot are camera axes)
    s = -eye[2] / dirs[..., 2].clamp(max=-1e-6)              # rays that miss the paper land far away
    x, y = eye[0] + s * dirs[..., 0], eye[1] + s * dirs[..., 1]
    half = cv.extent / 2
    grid = torch.stack([(x - cv.center_xy[0]) / half, (cv.center_xy[1] - y) / half], dim=-1)[None]
    sampled = F.grid_sample(paper[None] - blank, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (sampled[0] + blank).clamp(0, 1)


@torch.no_grad()
def oblique_picture(g: ActivatedGaussians, paper: torch.Tensor, cv: PaperCanvas, up_xy: Sequence[float],
                    spec: ObliqueSpec, raster: RasterSettings, blank: float) -> torch.Tensor:
    cam = camera(cv, view_azimuth(up_xy, spec), spec)
    out = render(g, cam, raster)                             # black background = premultiplied colour
    alpha = out.alpha[0].clamp(0, 1).permute(2, 0, 1)
    rgb = torch.minimum(out.rgb[0].clamp(0, 1).permute(2, 0, 1), alpha)
    below = paper_through(cam, paper.to(alpha.device), cv, blank)
    return (rgb + (1 - alpha) * below).cpu()
