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
``GuidedSpec(steps, guidance_scale, strength, stop_frac, length, sigma, motion, full_until, binarize, tint)``: before
``full_until`` the whole picture is pulled (layout), then only the views ``motion`` names, until ``stop_frac``.
``visible_mask(..., motion="shake")`` keeps only low x-frequency (one face, vertical bars); ``"coarse"`` keeps
what is low in both directions (the blurred picture only), so fine face lines are never painted into the scene.
``held(sdxl, x0, target, mask, spec, hue=None) -> x0``: one decode-pull-encode step (shared with ``stripes.cogen``).
``sample_guided(sdxl, prompt, negative, target, spec, generator, structure=None) -> (3, H, W)`` in [0, 1].
``structure`` (1 or 3, H, W): what the whole picture is pulled to before ``full_until`` instead of ``target``
(e.g. plain even stripes: a simple input that carries no face). ``hue`` (3, H, W), largest channel 1: the
colour the bright parts take when ``spec.tint`` > 0.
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
    motion: str = "both"      # "both": shake or nod views held; "shake": only the x-blur view; "coarse": blur only
    full_until: float = 0.0   # before this share of the steps the whole picture is pulled (sets the bar layout)
    binarize: float = 0.0     # > 0: after each pull every channel is pushed to 0 or 1 (sigmoid gain), so a
                              # brightness can only be carried by how wide the bright shapes are, not by grey
    tint: float = 0.0         # > 0 (with ``hue`` given): after each pull the picture is mixed this much toward
                              # its own brightness times ``hue``, so colour sits on the bright stripes only and
                              # the dark gaps stay black (no coloured shapes painted between the stripes)

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "GuidedSpec":
        return cls(int(m["steps"]), float(m["guidance_scale"]), float(m["strength"]), float(m["stop_frac"]),
                   int(m["length"]), float(m["sigma"]), str(m.get("motion", "both")),
                   float(m.get("full_until", 0.0)), float(m.get("binarize", 0.0)),
                   float(m.get("tint", 0.0)))


def visible_mask(size: int, length: int, sigma: float, motion: str = "both") -> torch.Tensor:
    f = torch.fft.fftfreq(size, dtype=torch.float64)
    low = torch.exp(-math.log(2.0) * (f * length) ** 2)      # 0.5 at one cycle per blur length
    lx, ly = low[None, :], low[:, None]
    eye = torch.exp(-2.0 * (math.pi * sigma) ** 2 * (f[None, :] ** 2 + f[:, None] ** 2))
    seen = {"both": lx + ly - lx * ly, "shake": lx.expand(size, size), "coarse": lx * ly}[motion]
    return seen * eye


def pull_visible(img: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, strength: float) -> torch.Tensor:
    """target (1, H, W): luminance pulled; target (3, H, W): each colour channel pulled to its own."""
    cur = (img if target.shape[0] == 3 else img.mean(0, keepdim=True)).double()
    diff = torch.fft.ifft2(torch.fft.fft2(target.to(cur) - cur) * mask.to(cur.device)).real
    return (img + strength * diff.to(img.dtype)).clamp(0, 1)


def held(sdxl: SDXLAdapter, x0: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, spec: GuidedSpec,
         hue: torch.Tensor | None = None) -> torch.Tensor:
    """One decode-pull-encode of a clean latent estimate: pull, then tint and binarize as ``spec`` says."""
    img = pull_visible(sdxl.decode(x0), target, mask, spec.strength)
    if spec.tint > 0 and hue is not None:
        img = torch.lerp(img, img.amax(0, keepdim=True) * hue.to(img), spec.tint)
    if spec.binarize > 0:
        img = torch.sigmoid(spec.binarize * (img - 0.5))
    return sdxl.encode(img)


@torch.no_grad()
def sample_guided(sdxl: SDXLAdapter, prompt: str, negative: str, target: torch.Tensor, spec: GuidedSpec,
                  generator: torch.Generator, structure: torch.Tensor | None = None,
                  hue: torch.Tensor | None = None) -> torch.Tensor:
    r, f = sdxl.resolution, sdxl.latent_factor
    eps_fn = sdxl.eps_fn(sdxl.text(prompt, negative), spec.guidance_scale)
    sched = sdxl.scheduler()
    sched.set_timesteps(spec.steps)
    ts = [int(t) for t in sched.timesteps]
    z = torch.randn((1, 4, r // f, r // f), generator=generator).to(sdxl.device)
    tgt = target.to(sdxl.device)
    early = tgt if structure is None else structure.to(sdxl.device)
    mask = visible_mask(r, spec.length, spec.sigma, spec.motion).to(sdxl.device)
    full = torch.ones_like(mask)
    for k, t in enumerate(ts):
        a_t = alpha_at(sched, t).to(z.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(z.device)
        eps = eps_fn(z, t)
        x0 = x0_from_eps(z, eps, a_t)
        progress = k / max(len(ts) - 1, 1)
        if progress < max(spec.stop_frac, spec.full_until):
            whole = progress < spec.full_until
            x0 = held(sdxl, x0, early if whole else tgt, full if whole else mask, spec, hue)
            eps = eps_from_x0(z, x0, a_t)
        z = ddim_prev(x0, eps, a_p)
    return sdxl.decode(z)
