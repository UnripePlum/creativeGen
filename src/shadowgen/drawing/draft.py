"""Plain SDXL-base text-to-image (DDIM, eta 0, classifier-free guidance): Arm D drafts.

Contract
--------
``generate_draft(sdxl, prompt, negative, seed, steps, guidance_scale) -> (3, H, W)`` in [0, 1],
deterministic given the seed; no constraint, no known region.
"""
from __future__ import annotations

import torch

from shadowgen.drawing.ddim_math import alpha_at, ddim_prev, prev_timestep, x0_from_eps
from shadowgen.drawing.sdxl import SDXLAdapter


@torch.no_grad()
def generate_draft(
    sdxl: SDXLAdapter, prompt: str, negative: str, seed: int, steps: int, guidance_scale: float
) -> torch.Tensor:
    sched = sdxl.scheduler()
    sched.set_timesteps(steps)
    eps_fn = sdxl.eps_fn(sdxl.text(prompt, negative), guidance_scale)
    n = sdxl.resolution // sdxl.latent_factor
    channels = sdxl.b.unet.config.in_channels
    gen = torch.Generator(device=sdxl.device).manual_seed(seed)
    x = torch.randn((1, channels, n, n), generator=gen, device=sdxl.device) * sched.init_noise_sigma
    for t in (int(t) for t in sched.timesteps):
        a_t = alpha_at(sched, t).to(x.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(x.device)
        eps = eps_fn(x, t)
        x = ddim_prev(x0_from_eps(x, eps, a_t), eps, a_p)
    return sdxl.decode(x)
