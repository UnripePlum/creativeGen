"""DDIM (eta = 0) with SDXL where every early step's clean estimate gets the pattern's low band.

Contract
--------
``HiddenSampleSpec(steps, guidance_scale, stop_frac, ramp_frac=0)``: the pull runs while
progress < stop_frac, fading linearly to 0 over the last ``ramp_frac`` (``weight(progress)``);
later steps only add detail. ``sample_hidden(sdxl, prompt, negative, pattern, guide, spec,
generator) -> (3, H, W)`` in [0, 1]; ``pattern`` (1, H, W) at the SDXL resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import torch

from shadowgen.drawing.ddim_math import alpha_at, ddim_prev, eps_from_x0, prev_timestep, x0_from_eps
from shadowgen.drawing.sdxl import SDXLAdapter
from shadowgen.hidden.guide import GuideSpec, pull_low


@dataclass(frozen=True)
class HiddenSampleSpec:
    steps: int
    guidance_scale: float
    stop_frac: float
    ramp_frac: float = 0.0   # the pull fades linearly to 0 over this much progress before stop_frac

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "HiddenSampleSpec":
        return cls(int(m["steps"]), float(m["guidance_scale"]), float(m["stop_frac"]),
                   float(m.get("ramp_frac", 0.0)))

    def weight(self, progress: float) -> float:
        """Share of the guide's strength used at ``progress`` in [0, 1]."""
        if progress >= self.stop_frac:
            return 0.0
        if self.ramp_frac <= 0:
            return 1.0
        return min(1.0, (self.stop_frac - progress) / self.ramp_frac)


@torch.no_grad()
def sample_hidden(sdxl: SDXLAdapter, prompt: str, negative: str, pattern: torch.Tensor, guide: GuideSpec,
                  spec: HiddenSampleSpec, generator: torch.Generator) -> torch.Tensor:
    r, f = sdxl.resolution, sdxl.latent_factor
    eps_fn = sdxl.eps_fn(sdxl.text(prompt, negative), spec.guidance_scale)
    sched = sdxl.scheduler()
    sched.set_timesteps(spec.steps)
    ts = [int(t) for t in sched.timesteps]
    z = torch.randn((1, 4, r // f, r // f), generator=generator).to(sdxl.device)
    pat = pattern.to(sdxl.device)
    for k, t in enumerate(ts):
        a_t = alpha_at(sched, t).to(z.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(z.device)
        eps = eps_fn(z, t)
        x0 = x0_from_eps(z, eps, a_t)
        w = spec.weight(k / max(len(ts) - 1, 1))
        if w > 0:
            g = replace(guide, strength=guide.strength * w)
            x0 = sdxl.encode(pull_low(sdxl.decode(x0), pat, g))
            eps = eps_from_x0(z, x0, a_t)
        z = ddim_prev(x0, eps, a_p)
    return sdxl.decode(z)
