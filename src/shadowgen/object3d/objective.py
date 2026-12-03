"""One score-distillation evaluation: random views of the Gaussians -> SD2 guidance loss.

Contract
--------
``DistillationObjective(spec, sd2, device, cpu_gen, dev_gen)`` precomputes the prompt embeddings;
``objective(params, progress) -> DistillationTerms`` (or ``objective.loss_for(g, covars, progress)``
for already-activated, possibly warped Gaussians with optional (N, 3, 3) covariances) renders ``train.batch_size`` random orbit
views on random solid backgrounds, encodes them with the VAE (differentiable), and returns the
surrogate loss whose gradient with respect to the latents is the guidance gradient
(``guidance.ScoreDistillation``), plus the rendered alpha and gsplat info.
``spec`` keys used: object, views, camera, background, render, guidance, train.batch_size.
Randomness per call, in this order: cameras, backgrounds, timesteps (``cpu_gen``); diffusion
noise (``dev_gen``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F

from shadowgen.object3d.cameras import sample_orbit_cameras
from shadowgen.object3d.gaussians import ActivatedGaussians, activate
from shadowgen.object3d.guidance import (NoisePredictor, TextConditioning, build_guidance, encode_prompts,
                                         sample_timesteps)
from shadowgen.object3d.prompts import prompt_table, view_labels
from shadowgen.object3d.render import RasterSettings, render


@dataclass(frozen=True)
class DistillationTerms:
    loss: torch.Tensor        # scalar surrogate; d loss / d latents = guidance gradient / batch
    alpha: torch.Tensor       # (B, H, W, 1) rendered alpha of the views
    info: dict
    timesteps: torch.Tensor   # (B,)


def sample_backgrounds(spec: Mapping[str, Any], batch: int, generator: torch.Generator) -> torch.Tensor:
    """White with probability ``white_probability``, else a uniform random solid colour."""
    colors = torch.rand(batch, 3, generator=generator)
    white = torch.rand(batch, generator=generator) < float(spec["white_probability"])
    colors[white] = 1.0
    return colors


def encode_images(vae: Any, images: torch.Tensor, resolution: int) -> torch.Tensor:
    """(B, 3, H, W) in [0, 1] -> SD latents (B, 4, r/8, r/8), differentiable, VAE in its own dtype."""
    if images.shape[-1] != resolution:
        images = F.interpolate(images, size=(resolution, resolution), mode="bilinear", align_corners=False)
    x = (images * 2 - 1).to(vae.dtype)
    return vae.encode(x).latent_dist.mean.float() * float(vae.config.scaling_factor)


class DistillationObjective:
    def __init__(self, spec: Mapping[str, Any], sd2: Any, device: str,
                 cpu_gen: torch.Generator, dev_gen: torch.Generator):
        self.spec, self.sd2, self.device, self.cpu_gen = spec, sd2, device, cpu_gen
        table = prompt_table(spec["object"], spec["views"])
        enc = lambda prompts: encode_prompts(sd2.text_encoder, sd2.tokenizer, prompts)  # noqa: E731
        self.target = dict(zip(table.labels, enc([table.target[k] for k in table.labels])))
        self.source = dict(zip(table.labels, enc([table.source[k] for k in table.labels])))
        self.uncond = enc([table.uncond])
        self.predictor = NoisePredictor(sd2.unet, sd2.scheduler_config, dev_gen)
        self.guidance = build_guidance(spec["guidance"], self.predictor)
        self.raster = RasterSettings.from_spec(spec["render"]["raster"])
        self.batch = int(spec["train"]["batch_size"])

    def __call__(self, params: Mapping[str, torch.Tensor], progress: float) -> DistillationTerms:
        return self.loss_for(activate(params), None, progress)

    def loss_for(self, g: ActivatedGaussians, covars: Optional[torch.Tensor], progress: float) -> DistillationTerms:
        spec, batch = self.spec, self.batch
        cams = sample_orbit_cameras(spec["camera"], batch, int(spec["render"]["train_size"]), self.cpu_gen)
        bg = sample_backgrounds(spec["background"], batch, self.cpu_gen).to(self.device)
        out = render(g, cams, self.raster, backgrounds=bg, covars=covars)
        latents = encode_images(self.sd2.vae, out.rgb.permute(0, 3, 1, 2), int(spec["guidance"]["resolution"]))

        labels = view_labels(cams.azimuth_deg, cams.elevation_deg, spec["views"])
        cond = TextConditioning(
            target=torch.stack([self.target[k] for k in labels]),
            uncond=self.uncond.expand(batch, -1, -1),
            source=torch.stack([self.source[k] for k in labels]),
        )
        t = sample_timesteps(spec["guidance"]["timestep"], progress, batch, self.predictor.num_train_timesteps,
                             self.cpu_gen).to(self.device)
        grad = torch.nan_to_num(self.guidance.at(progress).grad(latents.detach(), t, cond))
        loss = 0.5 * F.mse_loss(latents, (latents - grad).detach(), reduction="sum") / batch
        return DistillationTerms(loss=loss, alpha=out.alpha, info=out.info, timesteps=t)
