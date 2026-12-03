"""Training loss that asks the bar-picture module for the goal itself instead of a copy of the rule:
seen small = the portrait, seen large = no portrait. Differentiable versions of ``stripes.barscore``.

Contract
--------
Images are (B, 3, H, W) tensors in [0, 1].
``blur(x, sigma) -> x``                     Gaussian, reflect-padded.
``reveal(img, face, sigmas) -> (B,)``       mean correlation of the blurred picture with the blurred portrait.
``structure(img, face) -> (B,)``            mean SSIM of the luminances (Wang et al. 2004), as ``barscore``.
``contour(img, face, sigma) -> (B,)``       correlation of where brightness changes from row to row.
``ImageLossSpec``: timestep range the picture is judged at, viewing sizes, weights.
``image_loss(unet, vae, schedule, target, condition, face, text, spec, generator) -> (loss, parts)``:
``target``/``condition`` are latents, ``face`` the portrait image. The UNet's clean estimate at a noisy step
is decoded and judged: ``w_reveal * (1 - reveal) + w_structure * relu(structure) + w_contour * relu(contour)
+ w_binary * mean(x (1 - x))``, plus ``w_anchor`` times the usual noise error against the rule picture
(keeps the look: black ground, white bars, flat colours).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from shadowgen.shadowink import diffusion
from shadowgen.stripes.barscore import SSIM_C1, SSIM_C2, SSIM_SIGMA

KERNEL_SIGMAS = 3.0   # blur kernel half-width in sigmas


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(KERNEL_SIGMAS * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    b, c, h, w = x.shape
    y = F.conv2d(F.pad(x.reshape(b * c, 1, h, w), (r, r, 0, 0), mode="reflect"), k[:, :, None, :])
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k[:, :, :, None])
    return y.reshape(b, c, h, w)


def _corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a.flatten(1), b.flatten(1)
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-6)


def reveal(img: torch.Tensor, face: torch.Tensor, sigmas) -> torch.Tensor:
    return torch.stack([_corr(blur(img, s), blur(face, s)) for s in sigmas]).mean(0)


def structure(img: torch.Tensor, face: torch.Tensor) -> torch.Tensor:
    x, y = img.mean(1, keepdim=True), face.mean(1, keepdim=True)
    mx, my = blur(x, SSIM_SIGMA), blur(y, SSIM_SIGMA)
    vx, vy = blur(x * x, SSIM_SIGMA) - mx * mx, blur(y * y, SSIM_SIGMA) - my * my
    cov = blur(x * y, SSIM_SIGMA) - mx * my
    ssim = ((2 * mx * my + SSIM_C1) * (2 * cov + SSIM_C2)) / ((mx * mx + my * my + SSIM_C1) * (vx + vy + SSIM_C2))
    return ssim.flatten(1).mean(1)


def contour(img: torch.Tensor, face: torch.Tensor, sigma: float) -> torch.Tensor:
    def rows_change(a):
        s = blur(a.mean(1, keepdim=True), sigma)
        return blur((s[:, :, 1:] - s[:, :, :-1]).abs(), 2 * sigma)
    return _corr(rows_change(img), rows_change(face))


@dataclass(frozen=True)
class ImageLossSpec:
    t_min: int
    t_max: int
    view_px: tuple[int, ...]
    eye_sigma: float
    w_reveal: float
    w_structure: float
    w_contour: float
    w_binary: float
    w_anchor: float

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "ImageLossSpec":
        return cls(int(m["t_min"]), int(m["t_max"]), tuple(int(p) for p in m["view_px"]), float(m["eye_sigma"]),
                   float(m["w_reveal"]), float(m["w_structure"]), float(m["w_contour"]), float(m["w_binary"]),
                   float(m["w_anchor"]))


def image_loss(unet: Any, vae: Any, schedule: Any, target: torch.Tensor, condition: torch.Tensor,
               face: torch.Tensor, text: torch.Tensor, spec: ImageLossSpec,
               generator: torch.Generator) -> tuple[torch.Tensor, dict[str, float]]:
    b, dev = target.shape[0], target.device
    t = torch.randint(spec.t_min, spec.t_max, (b,), generator=generator, device=dev)
    noise = torch.randn(target.shape, generator=generator, device=dev)
    a = schedule.alphas_cumprod[t].view(-1, 1, 1, 1)
    noisy = a.sqrt() * target + (1 - a).sqrt() * noise
    eps = diffusion._eps(unet, noisy, condition, t, text)
    x0 = (noisy - (1 - a).sqrt() * eps) / a.sqrt()
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        dec = vae.decode((x0 / float(vae.config.scaling_factor)).to(vae.dtype)).sample
    img = (dec.float() / 2 + 0.5).clamp(0, 1)
    sigmas = [img.shape[-1] / px / 2.0 for px in spec.view_px]
    parts = {"reveal": reveal(img, face, sigmas).mean(), "structure": structure(img, face).mean(),
             "contour": contour(img, face, spec.eye_sigma).mean(), "binary": (img * (1 - img)).mean(),
             "anchor": F.mse_loss(eps, noise)}
    loss = (spec.w_reveal * (1 - parts["reveal"]) + spec.w_structure * F.relu(parts["structure"])
            + spec.w_contour * F.relu(parts["contour"]) + spec.w_binary * parts["binary"]
            + spec.w_anchor * parts["anchor"])
    return loss, {k: float(v.detach()) for k, v in parts.items()}
