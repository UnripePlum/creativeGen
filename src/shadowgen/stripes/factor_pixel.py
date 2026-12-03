"""Prompt-only stripe illusion: Factorized Diffusion (Geng et al. 2024) with the split made on decoded pictures.

No face picture and no code-made layout. At every DDIM step both prompts give a clean estimate from the same
latent; both are decoded, and the picture is put together in pixel frequency space: what a left-right shake
shows (low x-frequency) from the ``low`` prompt (the person), everything else (the bar edges) from the ``high``
prompt (the stripes). The result is encoded and the step continues. Splitting latent noise estimates instead
(``stripes.factor``) leaks between bands: stripes won and no face formed (diffuse_one r1).

Contract
--------
``PixelFactorSpec(steps, guidance_scale, cutoff_px, stop_frac)``: ``cutoff_px`` = shake blur length the split is
made for; after ``stop_frac`` of the steps only the ``high`` prompt runs (cleans the bars).
``mix_bands(low_img, high_img, mask) -> img``: (3, H, W) each in [0, 1], mask (H, W) = share taken from low_img.
``sample_factor_pixel(sdxl, prompts, negative, spec, generator) -> (3, H, W)``; prompts = {"low", "high"}.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from shadowgen.drawing.ddim_math import alpha_at, ddim_prev, eps_from_x0, prev_timestep, x0_from_eps
from shadowgen.drawing.sdxl import SDXLAdapter
from shadowgen.stripes.guided import visible_mask


@dataclass(frozen=True)
class PixelFactorSpec:
    steps: int
    guidance_scale: float
    cutoff_px: int
    stop_frac: float = 1.0

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "PixelFactorSpec":
        return cls(int(m["steps"]), float(m["guidance_scale"]), int(m["cutoff_px"]), float(m.get("stop_frac", 1.0)))


def mix_bands(low_img: torch.Tensor, high_img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(low_img.device)
    spec = torch.fft.fft2(low_img.double()) * m + torch.fft.fft2(high_img.double()) * (1 - m)
    return torch.fft.ifft2(spec).real.to(low_img.dtype).clamp(0, 1)


@torch.no_grad()
def sample_factor_pixel(sdxl: SDXLAdapter, prompts: Mapping[str, str], negative: str, spec: PixelFactorSpec,
                        generator: torch.Generator) -> torch.Tensor:
    r, f = sdxl.resolution, sdxl.latent_factor
    low_fn = sdxl.eps_fn(sdxl.text(prompts["low"], negative), spec.guidance_scale)
    high_fn = sdxl.eps_fn(sdxl.text(prompts["high"], negative), spec.guidance_scale)
    mask = visible_mask(r, spec.cutoff_px, 0.0, "shake")
    sched = sdxl.scheduler()
    sched.set_timesteps(spec.steps)
    ts = [int(t) for t in sched.timesteps]
    z = torch.randn((1, 4, r // f, r // f), generator=generator).to(sdxl.device)
    for k, t in enumerate(ts):
        a_t = alpha_at(sched, t).to(z.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(z.device)
        eps = high_fn(z, t)
        x0 = x0_from_eps(z, eps, a_t)
        if k / max(len(ts) - 1, 1) < spec.stop_frac:
            low = sdxl.decode(x0_from_eps(z, low_fn(z, t), a_t))
            x0 = sdxl.encode(mix_bands(low, sdxl.decode(x0), mask))
            eps = eps_from_x0(z, x0, a_t)
        z = ddim_prev(x0, eps, a_p)
    return sdxl.decode(z)
