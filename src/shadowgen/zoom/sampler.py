"""Joint DDIM sampling of a zoom stack with SDXL: one prompt per level, one shared clean estimate.

Every step: each level's latent gets its own CFG noise prediction (its own prompt); the predicted
clean latents are decoded, made consistent across levels (``zoom.stack.make_consistent``),
re-encoded, and the DDIM step (eta = 0) is taken towards that consistent estimate. The projection
runs while ``progress < stop_frac`` (late steps only refine detail, which consistency would blur).
After the last step the decoded stack is made consistent once more, so the returned images agree
exactly along the chain.

Contract
--------
``ZoomSampleSpec(steps, guidance_scale, factor, cyclic, weight, stop_frac, every)``.
``sample_stack(sdxl, prompts, negative, spec, generator, log) -> (N, 3, H, W)`` in [0, 1];
``prompts[i]`` describes level i (0 = widest). Deterministic for a given generator seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch

from shadowgen.drawing.ddim_math import alpha_at, ddim_prev, eps_from_x0, prev_timestep, x0_from_eps
from shadowgen.drawing.sdxl import SDXLAdapter
from shadowgen.zoom.stack import make_consistent


@dataclass(frozen=True)
class ZoomSampleSpec:
    steps: int
    guidance_scale: float
    factor: int
    cyclic: bool
    weight: float
    stop_frac: float
    every: int           # project every this many steps (1 = each step)

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "ZoomSampleSpec":
        return cls(**{k: m[k] for k in cls.__dataclass_fields__})


def _decode_all(sdxl: SDXLAdapter, z: torch.Tensor) -> torch.Tensor:
    return torch.stack([sdxl.decode(z[i:i + 1]) for i in range(len(z))])


def _encode_all(sdxl: SDXLAdapter, x: torch.Tensor) -> torch.Tensor:
    return torch.cat([sdxl.encode(x[i]) for i in range(len(x))])


@torch.no_grad()
def sample_stack(sdxl: SDXLAdapter, prompts: Sequence[str], negative: str, spec: ZoomSampleSpec,
                 generator: torch.Generator, log: Callable[[str], None] = print) -> torch.Tensor:
    n, r, f = len(prompts), sdxl.resolution, sdxl.latent_factor
    fns = [sdxl.eps_fn(sdxl.text(p, negative), spec.guidance_scale) for p in prompts]
    sched = sdxl.scheduler()
    sched.set_timesteps(spec.steps)
    ts = [int(t) for t in sched.timesteps]
    z = torch.randn((n, 4, r // f, r // f), generator=generator).to(sdxl.device)
    for k, t in enumerate(ts):
        a_t = alpha_at(sched, t).to(z.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(z.device)
        eps = torch.cat([fns[i](z[i:i + 1], t) for i in range(n)])
        x0 = x0_from_eps(z, eps, a_t)
        progress = k / max(len(ts) - 1, 1)
        if progress < spec.stop_frac and k % spec.every == 0:
            pix = make_consistent(_decode_all(sdxl, x0), spec.factor, spec.cyclic, spec.weight)
            x0 = _encode_all(sdxl, pix)
            eps = eps_from_x0(z, x0, a_t)
        z = ddim_prev(x0, eps, a_p)
        if k % 10 == 0:
            log(f"step {k + 1}/{len(ts)} t={t}")
    return make_consistent(_decode_all(sdxl, z), spec.factor, spec.cyclic, spec.weight).clamp(0, 1)
