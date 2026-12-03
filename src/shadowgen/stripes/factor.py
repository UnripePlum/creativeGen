"""Directional factorized diffusion: SDXL itself draws the two-face picture (no face image is made first).

At every DDIM step each prompt's noise estimate is split by direction in the latent's frequency plane and the
parts are summed (Factorized Diffusion, Geng et al. 2024, with directional instead of low/high-pass filters):
  low-x & high-y  (survives a left-right shake, gone in a nod)  <- prompt A
  high-x & low-y  (survives a nod, gone in a shake)              <- prompt B
  low-x & low-y   (seen by both)                                 <- mix of A and B
  high-x & high-y (seen by neither once the head moves)          <- texture prompt (e.g. fine lines)
The four weights add up to 1 at every frequency, so the sum is a valid noise estimate.

Contract
--------
``DirBands(cutoff_px)``: the split; ``cutoff_px`` is the motion blur length in image pixels the split is made for.
``band_masks(n, latent_factor, bands) -> dict[str, (n, n) tensor]`` with keys a, b, shared, texture.
``FactorSampleSpec(steps, guidance_scale, shared_a, cutoff_px, stop_frac)``: ``shared_a`` = share of A in the
shared band; after ``stop_frac`` of the steps the plain texture-free mix is used (fills detail only);
from ``texture_after`` of the steps on the shared band follows the texture prompt (0 = always: r2 showed the
faces then vanish, because the shared coarse band sets the whole layout; 1 = never).
``sample_factor(sdxl, prompts, negative, spec, generator) -> (3, H, W)`` in [0, 1];
``prompts`` = {"a": ..., "b": ..., "texture": ...}.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from shadowgen.drawing.ddim_math import alpha_at, ddim_prev, prev_timestep, x0_from_eps
from shadowgen.drawing.sdxl import SDXLAdapter


@dataclass(frozen=True)
class FactorSampleSpec:
    steps: int
    guidance_scale: float
    shared_a: float
    cutoff_px: float
    stop_frac: float = 1.0
    texture_after: float = 1.0   # from this share of the steps on, the shared band follows the texture prompt

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "FactorSampleSpec":
        return cls(int(m["steps"]), float(m["guidance_scale"]), float(m["shared_a"]), float(m["cutoff_px"]),
                   float(m.get("stop_frac", 1.0)), float(m.get("texture_after", 1.0)))


def band_masks(n: int, latent_factor: int, cutoff_px: float) -> dict[str, torch.Tensor]:
    f = torch.fft.fftfreq(n, dtype=torch.float64)          # cycles per latent pixel
    c = latent_factor / cutoff_px                           # same cutoff in latent units
    low = torch.exp(-math.log(2.0) * (f / c) ** 2)          # 0.5 at the cutoff
    lx, ly = low[None, :], low[:, None]
    return {"shared": lx * ly, "a": lx * (1 - ly), "b": (1 - lx) * ly, "texture": (1 - lx) * (1 - ly)}


def _apply(eps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifft2(torch.fft.fft2(eps.double()) * mask).real.to(eps.dtype)


@torch.no_grad()
def sample_factor(sdxl: SDXLAdapter, prompts: Mapping[str, str], negative: str, spec: FactorSampleSpec,
                  generator: torch.Generator) -> torch.Tensor:
    r, f = sdxl.resolution, sdxl.latent_factor
    fns = {k: sdxl.eps_fn(sdxl.text(p, negative), spec.guidance_scale) for k, p in prompts.items()}
    masks = {k: m.to(sdxl.device) for k, m in band_masks(r // f, f, spec.cutoff_px).items()}
    sched = sdxl.scheduler()
    sched.set_timesteps(spec.steps)
    ts = [int(t) for t in sched.timesteps]
    z = torch.randn((1, 4, r // f, r // f), generator=generator).to(sdxl.device)
    for k, t in enumerate(ts):
        e = {name: fn(z, t) for name, fn in fns.items()}
        progress = k / max(len(ts) - 1, 1)
        mix = spec.shared_a * e["a"] + (1 - spec.shared_a) * e["b"]
        shared = e["texture"] if progress >= spec.texture_after else mix
        tex = e["texture"] if progress < spec.stop_frac else mix
        eps = (_apply(e["a"], masks["a"]) + _apply(e["b"], masks["b"]) + _apply(shared, masks["shared"])
               + _apply(tex, masks["texture"]))
        a_t = alpha_at(sched, t).to(z.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(z.device)
        z = ddim_prev(x0_from_eps(z, eps, a_t), eps, a_p)
    return sdxl.decode(z)
