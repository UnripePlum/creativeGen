"""Bounds on Gaussian position and size that keep distillation from painting a backdrop.

Contract
--------
``suppress_outside(params, spec)`` sets the opacity of every Gaussian whose mean lies outside
the vertical cylinder (``radius`` around ``center_xy``, ``z_min`` <= z <= ``z_max``) to
``outside_opacity`` in place. Set it below the MCMC ``min_opacity`` and the strategy relocates
those Gaussians onto opaque ones at its next refinement. It also clamps every standard
deviation to ``max_scale``: without it a few Gaussians centred inside the cylinder grow to
several world units and form the backdrop anyway. Returns how many were suppressed.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch


@torch.no_grad()
def suppress_outside(params: Mapping[str, torch.Tensor], spec: Mapping[str, Any]) -> int:
    m = params["means"]
    cx, cy = (float(v) for v in spec["center_xy"])
    r2 = (m[:, 0] - cx) ** 2 + (m[:, 1] - cy) ** 2
    outside = (r2 > float(spec["radius"]) ** 2) | (m[:, 2] < float(spec["z_min"])) | (m[:, 2] > float(spec["z_max"]))
    params["opacities"][outside] = torch.logit(torch.tensor(float(spec["outside_opacity"])))
    params["scales"].clamp_(max=math.log(float(spec["max_scale"])))
    return int(outside.sum())
