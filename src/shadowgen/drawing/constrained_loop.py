"""DDIM (eta 0) with an x0 projection and optional latent blending: v2 sampler.

Contract
--------
``constrained_sample(eps_fn, scheduler, z_base, steps, init_strength, generator, projector,
projection, blend, resample) -> z0``.
Per step t -> t' with progress p = i / (n - 1) over the executed steps:
  x0  = x0_from_eps(x_t, eps_fn(x_t, t))
  if projection is active at p:  x0 <- lerp(x0, projector(x0, p), w(p));  eps <- eps_from_x0(x_t, x0)
  x_t' = ddim_prev(x0, eps)
  if blend is active (p < blend.until_frac): x_t' <- m * noised(z_base, t') + (1 - m) * x_t'
``projector(x0 latent, p) -> latent`` (decode -> constraint -> encode in the generator).
Start: SDEdit from ``z_base`` (see ``blended_loop.schedule``) or pure noise.
Resampling (RePaint time travel) as in ``blended_loop``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from shadowgen.drawing.blended_loop import EpsFn, noise_to, schedule
from shadowgen.drawing.constrained_types import BlendSpec, ProjectionSpec
from shadowgen.drawing.ddim_math import (
    alpha_at, ddim_prev, eps_from_x0, prev_timestep, renoise, x0_from_eps,
)
from shadowgen.drawing.types import ResampleSpec

LatentProjector = Callable[[torch.Tensor, float], torch.Tensor]


@dataclass(frozen=True)
class LatentBlend:
    spec: BlendSpec
    mask: torch.Tensor  # (1, 1, h, w) or (1, h, w) latent mask, 1 = hold to the base


def projection_weight(spec: ProjectionSpec, progress: float) -> Optional[float]:
    """w(progress), or None when the projection is inactive."""
    if not (spec.start_frac <= progress < spec.stop_frac):
        return None
    span = max(spec.stop_frac - spec.start_frac, 1e-8)
    u = (progress - spec.start_frac) / span
    return spec.w_start + (spec.w_end - spec.w_start) * u


def projected_step(
    x_t: torch.Tensor, eps: torch.Tensor, abar_t: torch.Tensor, abar_prev: torch.Tensor,
    x0_target: Optional[torch.Tensor], w: float,
) -> torch.Tensor:
    """One DDIM step whose x0 is pulled towards ``x0_target`` with weight ``w`` (pure)."""
    x0 = x0_from_eps(x_t, eps, abar_t)
    if x0_target is not None and w > 0:
        x0 = torch.lerp(x0, x0_target, w)
        eps = eps_from_x0(x_t, x0, abar_t)
    return ddim_prev(x0, eps, abar_prev)


def constrained_sample(
    eps_fn: EpsFn,
    scheduler,
    z_base: torch.Tensor,
    steps: int,
    init_strength: Optional[float],
    generator: torch.Generator,
    projector: Optional[LatentProjector],
    projection: Optional[ProjectionSpec],
    blend: Optional[LatentBlend],
    resample: ResampleSpec,
) -> torch.Tensor:
    ts = schedule(scheduler, steps, init_strength)
    if init_strength is None:
        x = torch.randn(z_base.shape, generator=generator, device=z_base.device, dtype=z_base.dtype)
    else:
        x = noise_to(z_base, alpha_at(scheduler, ts[0]), generator)
    m = None
    if blend is not None:
        m = blend.mask.to(z_base.device, z_base.dtype)
        m = m[None] if m.dim() == 3 else m
    n = len(ts)
    n_resample = int(resample.until_frac * n) if resample.count > 0 else 0

    for i, t in enumerate(ts):
        p = i / max(n - 1, 1)
        tp = prev_timestep(scheduler, t)
        a_t = alpha_at(scheduler, t).to(x.device, x.dtype)
        a_p = alpha_at(scheduler, tp).to(x.device, x.dtype)
        w = projection_weight(projection, p) if (projection is not None and projector is not None) else None
        repeats = resample.count if i < n_resample else 0
        for r in range(repeats + 1):
            eps = eps_fn(x, t)
            target = projector(x0_from_eps(x, eps, a_t), p) if w is not None else None
            x_prev = projected_step(x, eps, a_t, a_p, target, w or 0.0)
            if m is not None and p < blend.spec.until_frac:
                known = z_base if tp < 0 else noise_to(z_base, a_p, generator)
                x_prev = m * known + (1 - m) * x_prev
            if r < repeats:
                noise = torch.randn(x_prev.shape, generator=generator, device=x.device, dtype=x.dtype)
                x = renoise(x_prev, a_t / a_p, noise)
        x = x_prev
    return x
