"""Region-prompted DDIM with SDXL: each circle has its own prompt, the scene prompt fills the rest (training-free).

After the region-wise combination of MultiDiffusion (Bar-Tal et al., ICML 2023), re-implemented on a
single canvas: at every step the noise prediction is ``sum_i m_i * eps_i + m_bg * eps_bg`` with soft
per-circle masks ``m_i`` and ``m_bg = 1 - sum_i m_i`` (renormalised where circles overlap).
Bootstrapping (same paper): for the first ``boot_frac`` of the steps each circle's prediction sees the
circle over a noised backdrop instead of the scene, so the subject is drawn to fit the circle rather
than continuing the background. The backdrop is a random flat colour (``flat``, as in the paper) or the
scene's current mean colour (``scene_mean``, so leftovers blend in). From ``region_frac`` on, the whole
picture uses ``scene.joint`` so the soldiers and the scene settle into one photo.

Contract
--------
``Region(mask, prompt, negative)``: ``mask`` (1, H, W) in [0, 1] at image size.
``ScenePrompts(bg, joint, negative)``.
``RegionSampleSpec(steps, guidance_scale, region_frac, boot_frac, backdrop)`` (fractions of the step count).
``sample_regions(sdxl, regions, scene, spec, generator, init=None, strength=1.0) -> (3, H, W)`` in [0, 1].
With no regions the whole picture is sampled from ``scene.bg`` alone. With ``init`` (3, H, W) the run
starts from that picture noised to ``strength`` of the schedule (SDEdit, Meng et al., ICLR 2022) and
skips the earlier steps; ``progress`` keeps counting over the full schedule.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from shadowgen.drawing.ddim_math import alpha_at, ddim_prev, prev_timestep, x0_from_eps
from shadowgen.drawing.sdxl import SDXLAdapter


@dataclass(frozen=True)
class Region:
    mask: torch.Tensor
    prompt: str
    negative: str


@dataclass(frozen=True)
class ScenePrompts:
    bg: str
    joint: str
    negative: str


@dataclass(frozen=True)
class RegionSampleSpec:
    steps: int
    guidance_scale: float
    region_frac: float = 1.0
    boot_frac: float = 0.2
    backdrop: str = "flat"

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "RegionSampleSpec":
        return cls(int(m["steps"]), float(m["guidance_scale"]), float(m.get("region_frac", 1.0)),
                   float(m.get("boot_frac", 0.2)), str(m.get("backdrop", "flat")))


def _latent_masks(regions: Sequence[Region], shape, device) -> tuple[list[torch.Tensor], torch.Tensor]:
    ms = [F.interpolate(r.mask[None].to(device), size=shape, mode="bilinear", align_corners=False)
          for r in regions]
    total = torch.stack(ms).sum(0) if ms else torch.zeros((1, 1, *shape), device=device)
    scale = torch.clamp(total, min=1.0)            # overlapping circles share their pixels
    return [m / scale for m in ms], torch.clamp(1 - total, min=0.0)


@torch.no_grad()
def sample_regions(sdxl: SDXLAdapter, regions: Sequence[Region], scene: ScenePrompts, spec: RegionSampleSpec,
                   generator: torch.Generator, init: torch.Tensor | None = None,
                   strength: float = 1.0) -> torch.Tensor:
    r, f = sdxl.resolution, sdxl.latent_factor
    z = torch.randn((1, 4, r // f, r // f), generator=generator).to(sdxl.device)
    boot_noise = torch.randn(z.shape, generator=generator).to(sdxl.device)
    rgb = torch.rand(3, 1, 1, generator=generator)
    flat = sdxl.encode(rgb.expand(3, r, r).contiguous())
    ms, m_bg = _latent_masks(regions, z.shape[-2:], sdxl.device)
    eps_bg = sdxl.eps_fn(sdxl.text(scene.bg, scene.negative), spec.guidance_scale)
    eps_joint = sdxl.eps_fn(sdxl.text(scene.joint, scene.negative), spec.guidance_scale)
    eps_r = [sdxl.eps_fn(sdxl.text(reg.prompt, reg.negative), spec.guidance_scale) for reg in regions]
    sched = sdxl.scheduler()
    sched.set_timesteps(spec.steps)
    ts = [int(t) for t in sched.timesteps]
    start = 0
    if init is not None:
        start = min(len(ts) - 1, round((1 - strength) * len(ts)))
        a0 = alpha_at(sched, ts[start]).to(z.device)
        z = a0.sqrt() * sdxl.encode(init) + (1 - a0).sqrt() * z
    for k, t in enumerate(ts):
        if k < start:
            continue
        a_t = alpha_at(sched, t).to(z.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(z.device)
        progress = k / max(len(ts) - 1, 1)
        if not regions:
            eps = eps_bg(z, t)
        elif progress < spec.region_frac:
            e_bg = eps_bg(z, t)
            eps = m_bg * e_bg
            backdrop = None
            if progress < spec.boot_frac:
                base = flat
                if spec.backdrop == "scene_mean":
                    base = x0_from_eps(z, e_bg, a_t).mean(dim=(2, 3), keepdim=True).expand_as(z)
                backdrop = a_t.sqrt() * base + (1 - a_t).sqrt() * boot_noise
            for m, fn in zip(ms, eps_r):
                zi = z
                if backdrop is not None:                 # this circle alone over the backdrop
                    own = m / torch.clamp(m.amax(), min=1e-6)
                    zi = own * z + (1 - own) * backdrop
                eps = eps + m * fn(zi, t)
        else:
            eps = eps_joint(z, t)
        z = ddim_prev(x0_from_eps(z, eps, a_t), eps, a_p)
    return sdxl.decode(z)
