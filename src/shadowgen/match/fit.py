"""Fit a drawing region to a family shadow with a similarity transform (rotation, uniform scale,
translation, optional mirror), maximising soft IoU. CPU, batched.

Coordinates
-----------
Both masks are square; normalised coordinates in [-1, 1] (x = column, y = row, pixel centres).
A transform maps a draft point p to the family canvas: q = s * Rot(theta) * (Mx p) + t with
Mx = diag(-1, 1) when ``mirror`` else identity.

Contract
--------
``warp(mask (M, M), transforms (B, ...)) -> (B, M, M)``: masks pulled into the family frame.
``warp_image(image (C, H, W), transform, out) -> (C, out, out)``: the same map for an image;
samples that fall outside the draft are 0.
``moment_inits(region, target) -> list[Transform]``: centroid, principal axis and sqrt area ratio,
for both 180-degree options, with and without mirror (4 transforms).
``elongation(mask) -> float``: sqrt(major / minor principal second moment), for prefiltering.
``fit(region, targets (N, M, M), spec, generator) -> list[Fit]``: every (entry, init) scored at its
moment init in one batch; the ``spec.keep_top`` best are refined by ``spec.rounds`` rounds of
random local search (``spec.samples`` per round, step sizes shrinking by ``spec.shrink``); one
``Fit`` per refined candidate, best first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Transform:
    theta: float
    scale: float
    tx: float
    ty: float
    mirror: bool


@dataclass(frozen=True)
class FitSpec:
    keep_top: int
    rounds: int
    samples: int
    step_theta: float     # radians
    step_log_scale: float
    step_shift: float     # normalised units
    shrink: float


@dataclass(frozen=True)
class Fit:
    entry: int
    transform: Transform
    iou: float


def _coords(m: int) -> torch.Tensor:
    return (torch.arange(m, dtype=torch.float32) + 0.5) / m * 2 - 1


def moments(mask: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """(centroid (2,) as (x, y), principal angle, area in normalised units^2)."""
    m = mask.float()
    n = m.shape[-1]
    c = _coords(n)
    w = m.sum().clamp_min(1e-8)
    x, y = c[None, :].expand(n, n), c[:, None].expand(n, n)
    cx, cy = (m * x).sum() / w, (m * y).sum() / w
    mu20 = (m * (x - cx) ** 2).sum() / w
    mu02 = (m * (y - cy) ** 2).sum() / w
    mu11 = (m * (x - cx) * (y - cy)).sum() / w
    angle = 0.5 * math.atan2(float(2 * mu11), float(mu20 - mu02))
    return torch.stack([cx, cy]), angle, float(w) * (2.0 / n) ** 2


def elongation(mask: torch.Tensor) -> float:
    """sqrt of the ratio of the principal second moments (1 = round, larger = longer)."""
    m = mask.float()
    n = m.shape[-1]
    c = _coords(n)
    w = m.sum().clamp_min(1e-8)
    x, y = c[None, :].expand(n, n), c[:, None].expand(n, n)
    cx, cy = (m * x).sum() / w, (m * y).sum() / w
    a = (m * (x - cx) ** 2).sum() / w
    b = (m * (y - cy) ** 2).sum() / w
    cxy = (m * (x - cx) * (y - cy)).sum() / w
    root = ((a - b) ** 2 / 4 + cxy ** 2).sqrt()
    lo = ((a + b) / 2 - root).clamp_min(1e-10)
    return float((((a + b) / 2 + root) / lo).sqrt())


def _rot(theta: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def _params(ts: list[Transform]) -> torch.Tensor:
    return torch.tensor([[t.theta, math.log(t.scale), t.tx, t.ty, float(t.mirror)] for t in ts])


def _to_transforms(p: torch.Tensor) -> list[Transform]:
    return [Transform(float(a), math.exp(float(b)), float(c), float(d), bool(e > 0.5)) for a, b, c, d, e in p]


def _grid(params: torch.Tensor, out_size: int) -> torch.Tensor:
    """(B, 5) params -> sampling grid of the draft at each family pixel."""
    rot_inv = _rot(-params[:, 0]) / params[:, 1].exp()[:, None, None]
    mx = torch.ones(params.shape[0], 2, 1)
    mx[:, 0, 0] = 1 - 2 * params[:, 4]
    a = mx * rot_inv                                  # p = Mx R(-theta)/s (q - t)
    t = params[:, 2:4, None]
    theta = torch.cat([a, -a @ t], dim=2)
    return F.affine_grid(theta, (params.shape[0], 1, out_size, out_size), align_corners=False)


def warp(mask: torch.Tensor, params: torch.Tensor, out_size: int) -> torch.Tensor:
    """params (B, 5) = (theta, log s, tx, ty, mirror) -> (B, out, out) mask in the family frame."""
    src = mask.float()[None, None].expand(params.shape[0], 1, -1, -1)
    return F.grid_sample(src, _grid(params, out_size), mode="bilinear", padding_mode="zeros",
                         align_corners=False)[:, 0]


def warp_image(image: torch.Tensor, transform: Transform, out_size: int) -> torch.Tensor:
    """(C, H, W) draft -> (C, out, out) in the family frame. Samples outside the draft are 0."""
    return F.grid_sample(
        image.float()[None], _grid(_params([transform]), out_size), mode="bilinear",
        padding_mode="zeros", align_corners=False,
    )[0]


def soft_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    inter = torch.minimum(a, b).flatten(1).sum(1)
    union = torch.maximum(a, b).flatten(1).sum(1).clamp_min(1e-8)
    return inter / union


def moment_inits(region: torch.Tensor, target: torch.Tensor) -> list[Transform]:
    c_v, phi_v, area_v = moments(target)
    out = []
    for mirror in (False, True):
        r = region.flip(-1) if mirror else region
        c_r, phi_r, area_r = moments(r)
        s = math.sqrt(area_v / max(area_r, 1e-8))
        for k in (0.0, math.pi):
            th = phi_v - phi_r + k
            t = c_v - s * (_rot(torch.tensor(th)) @ c_r)
            out.append(Transform(th, s, float(t[0]), float(t[1]), mirror))
    return out


def fit(region: torch.Tensor, targets: torch.Tensor, spec: FitSpec, generator: torch.Generator) -> list[Fit]:
    m = targets.shape[-1]
    cands, idx = [], []
    for e in range(targets.shape[0]):
        for t in moment_inits(region, targets[e]):
            cands.append(t)
            idx.append(e)
    p = _params(cands)
    ious = soft_iou(warp(region, p, m), targets[torch.tensor(idx)])
    order = torch.argsort(ious, descending=True)[: spec.keep_top]
    steps = torch.tensor([spec.step_theta, spec.step_log_scale, spec.step_shift, spec.step_shift, 0.0])
    fits = []
    for o in order.tolist():
        best, best_iou, tgt = p[o].clone(), float(ious[o]), targets[idx[o]][None]
        for r in range(spec.rounds):
            noise = (torch.rand(spec.samples, 5, generator=generator) * 2 - 1) * steps * (spec.shrink ** r)
            trial = best[None] + noise
            got = soft_iou(warp(region, trial, m), tgt.expand(spec.samples, -1, -1))
            j = int(torch.argmax(got))
            if float(got[j]) > best_iou:
                best, best_iou = trial[j], float(got[j])
        fits.append(Fit(idx[o], _to_transforms(best[None])[0], best_iou))
    return sorted(fits, key=lambda f: -f.iou)
