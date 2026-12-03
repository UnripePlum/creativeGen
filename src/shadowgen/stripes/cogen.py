"""Face and stripe picture generated together in one run, from two prompts and a seed. No stored face image.

Two SDXL samples run side by side on the same schedule. Sample F follows the face prompt freely. Sample S follows
the stripe prompt; at every step only the coarse brightness of its clean estimate (what a shrunk picture shows)
is moved toward F's clean estimate of that same step, and its bright parts take F's coarse colour
(``stripes.guided.held``). Early steps hold S to ``structure`` (plain even stripes, a simple input with no face).
Nothing is read from disk and nothing made by a rule decides where the face is: F is being generated while S is.

Contract
--------
``CoGenSpec(guided, target_range, saturation, hue_px, hue_cut)``: ``guided`` as ``stripes.guided.GuidedSpec``;
``target_range`` (lo, hi) maps F's brightness to the stripe picture's coarse brightness; ``saturation`` boosts
F's colour before it tints the stripes; ``hue_px`` is the box-blur size of that colour.
``face_target(img, lo, hi) -> (1, H, W)`` (brightness stretched to its own range, then mapped); ``face_hue(img, saturation, px, cut=0) -> (3, H, W)``, largest channel 1;
``cut`` > 0 makes every channel 0 or 1 (flat primary colours).
``sample_cogenerated(sdxl, face_prompt, face_negative, stripe_prompt, stripe_negative, spec, generator,
structure) -> (picture, face)``, both (3, H, W) in [0, 1]; ``face`` is F's final sample (for scoring only).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from shadowgen.drawing.ddim_math import alpha_at, ddim_prev, eps_from_x0, prev_timestep, x0_from_eps
from shadowgen.drawing.sdxl import SDXLAdapter
from shadowgen.stripes.guided import GuidedSpec, held, visible_mask


@dataclass(frozen=True)
class CoGenSpec:
    guided: GuidedSpec
    target_range: tuple[float, float]
    saturation: float
    hue_px: int
    hue_cut: float = 0.0      # > 0: each colour channel of the hue becomes 0 or 1 at this level, so the bars
                              # take only white, red, yellow, blue ... (a simple flat palette)

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "CoGenSpec":
        lo, hi = (float(v) for v in m["target_range"])
        return cls(GuidedSpec.from_mapping(m), (lo, hi), float(m["saturation"]), int(m["hue_px"]),
                   float(m.get("hue_cut", 0.0)))


STRETCH_PCT = (0.02, 0.98)     # brightness percentiles mapped to 0 and 1 before the range is applied


def face_target(img: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Brightness of the face, stretched to its own dark and bright ends, mapped to [lo, hi]: ``lo`` is the
    bar coverage left in the darkest part (bars never vanish), ``hi`` in the brightest."""
    lum = img.mean(0, keepdim=True)
    q = torch.quantile(F.avg_pool2d(lum[None], 8).flatten().float(), torch.tensor(STRETCH_PCT, device=lum.device))
    lum = ((lum - q[0]) / (q[1] - q[0] + 1e-6)).clamp(0, 1)
    return lo + (hi - lo) * lum


def face_hue(img: torch.Tensor, saturation: float, px: int, cut: float = 0.0) -> torch.Tensor:
    grey = img.mean(0, keepdim=True)
    vivid = (grey + saturation * (img - grey)).clamp(0, 1)
    k = px | 1                                              # odd box size keeps the picture size
    soft = F.avg_pool2d(vivid[None], k, 1, k // 2)[0]
    hue = soft / (soft.amax(0, keepdim=True) + 1e-6)
    return (hue > cut).to(hue.dtype) if cut > 0 else hue


@torch.no_grad()
def sample_cogenerated(sdxl: SDXLAdapter, face_prompt: str, face_negative: str, stripe_prompt: str,
                       stripe_negative: str, spec: CoGenSpec, generator: torch.Generator,
                       structure: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g = spec.guided
    r, f = sdxl.resolution, sdxl.latent_factor
    eps_face = sdxl.eps_fn(sdxl.text(face_prompt, face_negative), g.guidance_scale)
    eps_stripe = sdxl.eps_fn(sdxl.text(stripe_prompt, stripe_negative), g.guidance_scale)
    sched = sdxl.scheduler()
    sched.set_timesteps(g.steps)
    ts = [int(t) for t in sched.timesteps]
    zf = torch.randn((1, 4, r // f, r // f), generator=generator).to(sdxl.device)
    zs = torch.randn((1, 4, r // f, r // f), generator=generator).to(sdxl.device)
    mask = visible_mask(r, g.length, g.sigma, g.motion).to(sdxl.device)
    full, early = torch.ones_like(mask), structure.to(sdxl.device)
    lo, hi = spec.target_range
    for k, t in enumerate(ts):
        a_t = alpha_at(sched, t).to(zf.device)
        a_p = alpha_at(sched, prev_timestep(sched, t)).to(zf.device)
        ef = eps_face(zf, t)
        xf = x0_from_eps(zf, ef, a_t)
        es = eps_stripe(zs, t)
        xs = x0_from_eps(zs, es, a_t)
        progress = k / max(len(ts) - 1, 1)
        if progress < g.full_until:
            xs = held(sdxl, xs, early, full, g)
            es = eps_from_x0(zs, xs, a_t)
        elif progress < g.stop_frac:
            face_now = sdxl.decode(xf).clamp(0, 1)          # the face as far as it is generated at this step
            hue = face_hue(face_now, spec.saturation, spec.hue_px, spec.hue_cut)
            # a coloured bar is darker than a white one of the same width: ask for that much less brightness,
            # so the face sets how wide the bars are, never fills the gaps between them
            dim = torch.lerp(torch.ones_like(hue[:1]), hue.mean(0, keepdim=True), g.tint)
            xs = held(sdxl, xs, face_target(face_now, lo, hi) * dim, mask, g, hue)
            es = eps_from_x0(zs, xs, a_t)
        zf, zs = ddim_prev(xf, ef, a_p), ddim_prev(xs, es, a_p)
    return sdxl.decode(zs), sdxl.decode(zf)
