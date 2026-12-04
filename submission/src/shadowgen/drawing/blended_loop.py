"""Training-free known-region sampling: blended latent diffusion / RePaint over DDIM.

Contract
--------
``blended_sample(eps_fn, scheduler, z_known, latent_mask, steps, init_strength, resample,
generator) -> z0``. ``eps_fn(x_t, t)`` predicts noise for float32 latents (1, C, h, w).
After every DDIM step t -> t', the known cells (``latent_mask`` == 1) are replaced by
``z_known`` noised to level t' (exactly ``z_known`` after the last step).
``init_strength``: None starts from pure noise over the full schedule; s in (0, 1] starts from
``z_known`` noised to the level of the first of the last round(s * steps) steps (SDEdit).
``resample`` (RePaint time travel, jump 1): during the first ``until_frac`` of the executed
steps, each step is undone (re-noised t' -> t) and redone ``count`` extra times.
The scheduler must be a diffusers ``DDIMScheduler``; its config is not modified.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from shadowgen.drawing.types import ResampleSpec

EpsFn = Callable[[torch.Tensor, int], torch.Tensor]


def _alpha(scheduler, t: int) -> torch.Tensor:
    return scheduler.alphas_cumprod[t] if t >= 0 else scheduler.final_alpha_cumprod


def _prev_t(scheduler, t: int) -> int:
    return t - scheduler.config.num_train_timesteps // scheduler.num_inference_steps


def _randn(like: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(like.shape, generator=generator, device=like.device, dtype=like.dtype)


def noise_to(z: torch.Tensor, a: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    a = a.to(z.device, z.dtype)
    return a.sqrt() * z + (1 - a).sqrt() * _randn(z, generator)


def schedule(scheduler, steps: int, init_strength: Optional[float]) -> list[int]:
    scheduler.set_timesteps(steps)
    ts = [int(t) for t in scheduler.timesteps]
    if init_strength is None:
        return ts
    n = max(1, min(steps, round(init_strength * steps)))
    return ts[steps - n :]


def blended_sample(
    eps_fn: EpsFn,
    scheduler,
    z_known: torch.Tensor,
    latent_mask: torch.Tensor,
    steps: int,
    init_strength: Optional[float],
    resample: ResampleSpec,
    generator: torch.Generator,
) -> torch.Tensor:
    ts = schedule(scheduler, steps, init_strength)
    m = latent_mask.to(z_known.device, z_known.dtype)[None] if latent_mask.dim() == 3 else latent_mask
    if init_strength is None:
        x = _randn(z_known, generator) * scheduler.init_noise_sigma
    else:
        x = noise_to(z_known, _alpha(scheduler, ts[0]), generator)
    n_resample_steps = int(resample.until_frac * len(ts)) if resample.count > 0 else 0

    for i, t in enumerate(ts):
        tp = _prev_t(scheduler, t)
        repeats = resample.count if i < n_resample_steps else 0
        for r in range(repeats + 1):
            x_prev = scheduler.step(eps_fn(x, t), t, x).prev_sample
            known_tp = z_known if tp < 0 else noise_to(z_known, _alpha(scheduler, tp), generator)
            x_prev = m * known_tp + (1 - m) * x_prev
            if r < repeats:  # time travel back: q(x_t | x_t') with a_t / a_t'
                ratio = (_alpha(scheduler, t) / _alpha(scheduler, tp)).to(x.device, x.dtype)
                x = ratio.sqrt() * x_prev + (1 - ratio).sqrt() * _randn(x_prev, generator)
        x = x_prev
    return x
