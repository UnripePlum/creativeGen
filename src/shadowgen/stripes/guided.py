"""SDXL draws the stripe picture while its head-motion views are held to a solved layout.

The solved picture (``stripes.solve``: shake view = face A, nod view = face B, both faces SDXL outputs) fixes
only what a moving viewer sees: content with low x-frequency (seen when shaking) or low y-frequency (seen when
nodding), below the eye's blur. At every early DDIM step the clean estimate is decoded and exactly that visible
part of its luminance is moved toward the solved picture's; the rest (fine lines at every angle, the texture) is
left to SDXL and the prompt. Same decode-pull-encode loop as ``hidden.sampler`` (Factorized Diffusion style),
with a directional instead of an isotropic filter. Every pixel of the output is decoded by SDXL.

Contract
--------
``visible_mask(size, length, sigma) -> (size, size) tensor`` in [0, 1]: the share of each frequency a shaking or
nodding viewer sees; ``length`` = motion blur px, ``sigma`` = eye blur px.
``pull_visible(img, target, mask, strength) -> img``: img (3, H, W), target (1 or 3, H, W), both in [0, 1];
a 1-channel target holds the luminance, a 3-channel one each colour channel (RGB-split bars).
``GuidedSpec(steps, guidance_scale, strength, stop_frac, length, sigma, motion, full_until)``: before
``full_until`` the whole picture is pulled (layout), then only the views ``motion`` names, until ``stop_frac``.
``visible_mask(..., motion="shake")`` keeps only low x-frequency (one face, vertical bars).
``sample_guided(sdxl, prompt, negative, target, spec, generator) -> (3, H, W)`` in [0, 1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from shadowgen.drawing.ddim_math import alpha_at, ddim_prev, eps_from_x0, prev_timestep, x0_from_eps
from shadowgen.drawing.sdxl import SDXLAdapter


@dataclass(frozen=True)
class GuidedSpec:
    steps: int
    guidance_scale: float
    strength: float
    stop_frac: float
    length: int
    sigma: float
    motion: str = "both"      # "both": shake or nod views held; "shake": only the shake (x-blur) view
    full_until: float = 0.0   # before this share of the steps the whole picture is pulled (sets the bar layout)

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "GuidedSpec":
        return cls(int(m["steps"]), float(m["guidance_scale"]), float(m["strength"]), float(m["stop_frac"]),
                   int(m["length"]), float(m["sigma"]), str(m.get("motion", "both")),
                   float(m.get("full_until", 0.0)))


def visible_mask(size: int, length: int, sigma: float, motion: str = "both") -> torch.Tensor:
    f = torch.fft.fftfreq(size, dtype=torch.float64)
    low = torch.exp(-math.log(2.0) * (f * length) ** 2)      # 0.5 at one cycle per blur length
    lx, ly = low[None, :], low[:, None]
    eye = torch.exp(-2.0 * (math.pi * sigma) ** 2 * (f[None, :] ** 2 + f[:, None] ** 2))
    seen = {"both": lx + ly - lx * ly, "shake": lx.expand(size, size)}[motion]
    return seen * eye


def pull_visible(img: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, strength: float) -> torch.Tensor:
    """target (1, H, W): luminance pulled; target (3, H, W): each colour channel pulled to its own."""
    cur = (img if target.shape[0] == 3 else img.mean(0, keepdim=True)).double()
    diff = torch.fft.ifft2(torch.fft.fft2(target.to(cur) - cur) * mask.to(cur.device)).real
    return (img + strength * diff.to(img.dtype)).clamp(0, 1)


@torch.no_grad()
def sample_guided(sdxl: SDXLAdapter, prompt: str, negative: str, target: torch.Tensor, spec: GuidedSpec,
                  generator: torch.Generator) -> torch.Tensor:
    r, f = sdxl.resolution, sdxl.latent_factor
    eps_fn = sdxl.eps_fn(sdxl.text(prompt, negative), spec.guidance_scale)
    sched = sdxl.scheduler()
    sched.set_timesteps(spec.steps)
    ts = [int(t) for t in sched.timesteps]
    z = torch.randn((1, 4, r // f, r // f), generator=generator).to(sdxl.device)
    tgt = target.to(sdxl.device)
    mask = visible_mask(r, spec.length, spec.sigma, spec.motion).to(sdxl.device)
    full = torch.ones_like(mask)
    for k, t in enumerate(ts):
        a_t = alpha_at(sched, t).to(z.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(z.device)
        eps = eps_fn(z, t)
        x0 = x0_from_eps(z, eps, a_t)
        progress = k / max(len(ts) - 1, 1)
        if progress < max(spec.stop_frac, spec.full_until):
            m = full if progress < spec.full_until else mask
            x0 = sdxl.encode(pull_visible(sdxl.decode(x0), tgt, m, spec.strength))
            eps = eps_from_x0(z, x0, a_t)
        z = ddim_prev(x0, eps, a_p)
    return sdxl.decode(z)
