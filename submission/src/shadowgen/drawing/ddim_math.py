"""DDIM (eta = 0) arithmetic on epsilon-prediction latents, as pure functions.

Contract
--------
``x0_from_eps(x_t, eps, abar_t)``  = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t)
``eps_from_x0(x_t, x0, abar_t)``   = (x_t - sqrt(abar_t) x0) / sqrt(1 - abar_t)
``ddim_prev(x0, eps, abar_prev)``  = sqrt(abar_prev) x0 + sqrt(1 - abar_prev) eps
``renoise(x_prev, ratio, noise)``  = sqrt(ratio) x_prev + sqrt(1 - ratio) noise, ratio = abar_t/abar_prev
(a forward jump t' -> t, used for RePaint-style time travel).
``alpha_at(scheduler, t)`` reads abar from a diffusers DDIM scheduler (final alpha for t < 0);
``prev_timestep(scheduler, t)`` follows DDIM's spacing.
"""
from __future__ import annotations

import torch


def x0_from_eps(x_t: torch.Tensor, eps: torch.Tensor, abar_t: torch.Tensor) -> torch.Tensor:
    return (x_t - (1 - abar_t).sqrt() * eps) / abar_t.sqrt()


def eps_from_x0(x_t: torch.Tensor, x0: torch.Tensor, abar_t: torch.Tensor) -> torch.Tensor:
    return (x_t - abar_t.sqrt() * x0) / (1 - abar_t).sqrt()


def ddim_prev(x0: torch.Tensor, eps: torch.Tensor, abar_prev: torch.Tensor) -> torch.Tensor:
    return abar_prev.sqrt() * x0 + (1 - abar_prev).sqrt() * eps


def renoise(x_prev: torch.Tensor, ratio: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return ratio.sqrt() * x_prev + (1 - ratio).sqrt() * noise


def alpha_at(scheduler, t: int) -> torch.Tensor:
    return scheduler.alphas_cumprod[t] if t >= 0 else scheduler.final_alpha_cumprod


def prev_timestep(scheduler, t: int) -> int:
    return t - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
