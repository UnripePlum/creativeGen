"""Encoding, training loss and sampling for the condition-concatenated SD2 UNet.

Contract
--------
Images are (B, 3, H, W) floats in [0, 1]. Latents are scaled by the VAE's ``scaling_factor``.

``encode_text(bundle, prompts) -> (B, 77, D)``
``encode_image(vae, images) -> (B, 4, H/8, W/8)``   posterior mean
``decode_image(vae, latents) -> (B, 3, H, W)``
``Schedule(scheduler_config, device)``              forward-noising constants; epsilon models only
``training_loss(unet, schedule, target, condition, text, null_text, drops, generator) -> scalar``
    Mean squared error on the noise. ``drops`` gives the probabilities of replacing the text by
    the empty prompt, the condition latent by zeros, or both (classifier-free guidance,
    Ho and Salimans, arXiv 2207.12598).
``sample(unet, schedule, condition, text, null_text, spec, generator) -> latents``
    DDIM (Song et al., arXiv 2010.02502), eta 0, with separate text and condition guidance:
      e = e(0, 0) + s_c (e(c, 0) - e(0, 0)) + s_t (e(c, t) - e(c, 0))
    (the two-scale form of InstructPix2Pix, arXiv 2211.09800).
    With ``spec.start_from_condition`` the first latent is the condition noised to the first
    timestep instead of pure noise. SD2's schedule keeps a little signal at the last timestep,
    so in training the noisiest input still carried the picture's overall brightness (white
    paper); pure noise carries a mid-gray one and the sampler cannot recover from it
    (Lin et al., arXiv 2305.08891). The condition is the target minus its thin lines, so it
    supplies that brightness.
The UNet runs under fp16 autocast.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch


@dataclass(frozen=True)
class Drops:
    text: float
    condition: float
    both: float


@dataclass(frozen=True)
class SampleSpec:
    steps: int
    text_scale: float
    condition_scale: float
    start_from_condition: bool

    @staticmethod
    def from_mapping(m: Mapping) -> "SampleSpec":
        return SampleSpec(int(m["steps"]), float(m["text_scale"]), float(m["condition_scale"]),
                          bool(m["start_from_condition"]))

    @property
    def tag(self) -> str:
        """Short name of these settings, used in output folder names."""
        start = "cond" if self.start_from_condition else "noise"
        return f"t{self.text_scale:g}_c{self.condition_scale:g}_{start}"


@torch.no_grad()
def encode_text(bundle: Any, prompts: Sequence[str]) -> torch.Tensor:
    tokens = bundle.tokenizer(
        list(prompts), padding="max_length", truncation=True,
        max_length=bundle.tokenizer.model_max_length, return_tensors="pt",
    )
    return bundle.text_encoder(tokens.input_ids.to(bundle.text_encoder.device))[0].float()


@torch.no_grad()
def encode_image(vae: Any, images: torch.Tensor) -> torch.Tensor:
    x = (images * 2 - 1).to(vae.dtype)
    return vae.encode(x).latent_dist.mean.float() * float(vae.config.scaling_factor)


@torch.no_grad()
def decode_image(vae: Any, latents: torch.Tensor) -> torch.Tensor:
    x = vae.decode((latents / float(vae.config.scaling_factor)).to(vae.dtype)).sample.float()
    return (x / 2 + 0.5).clamp(0, 1)


class Schedule:
    def __init__(self, scheduler_config: Mapping[str, Any], device: torch.device | str):
        import diffusers

        prediction = scheduler_config.get("prediction_type", "epsilon")
        if prediction != "epsilon":
            raise ValueError(f"expected an epsilon-prediction model, got {prediction!r}")
        self.config = dict(scheduler_config)
        ddpm = diffusers.DDPMScheduler.from_config(self.config)
        self.alphas_cumprod = ddpm.alphas_cumprod.to(device, torch.float32)
        self.num_train_timesteps = int(ddpm.config.num_train_timesteps)

    def ddim(self, steps: int, device: torch.device | str) -> Any:
        import diffusers

        scheduler = diffusers.DDIMScheduler.from_config(self.config)
        scheduler.set_timesteps(steps, device=device)
        return scheduler


def _eps(unet: Any, x: torch.Tensor, condition: torch.Tensor, t: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        out = unet(torch.cat([x, condition], dim=1), t, encoder_hidden_states=text).sample
    return out.float()


def training_loss(unet: Any, schedule: Schedule, target: torch.Tensor, condition: torch.Tensor,
                  text: torch.Tensor, null_text: torch.Tensor, drops: Drops,
                  generator: torch.Generator) -> torch.Tensor:
    batch, device = target.shape[0], target.device
    rand = lambda *shape: torch.rand(*shape, generator=generator, device=device)  # noqa: E731
    u = rand(batch)
    drop_text = u < drops.text + drops.both
    drop_condition = (u >= drops.text) & (u < drops.text + drops.both + drops.condition)
    text = torch.where(drop_text.view(-1, 1, 1), null_text.expand_as(text), text)
    condition = condition * (~drop_condition).view(-1, 1, 1, 1)
    t = torch.randint(0, schedule.num_train_timesteps, (batch,), generator=generator, device=device)
    noise = torch.randn(target.shape, generator=generator, device=device)
    a = schedule.alphas_cumprod[t].view(-1, 1, 1, 1)
    noisy = a.sqrt() * target + (1 - a).sqrt() * noise
    return torch.nn.functional.mse_loss(_eps(unet, noisy, condition, t, text), noise)


@torch.no_grad()
def sample(unet: Any, schedule: Schedule, condition: torch.Tensor, text: torch.Tensor,
           null_text: torch.Tensor, spec: SampleSpec, generator: torch.Generator) -> torch.Tensor:
    batch, device = condition.shape[0], condition.device
    scheduler = schedule.ddim(spec.steps, device)
    x = torch.randn(condition.shape, generator=generator, device=device) * float(scheduler.init_noise_sigma)
    if spec.start_from_condition:
        a = schedule.alphas_cumprod[int(scheduler.timesteps[0])]
        x = a.sqrt() * condition + (1 - a).sqrt() * x
    null = null_text.expand_as(text)
    zeros = torch.zeros_like(condition)
    for t in scheduler.timesteps:
        e_cond_text, e_cond, e_none = _eps(
            unet, x.repeat(3, 1, 1, 1), torch.cat([condition, condition, zeros]),
            t.expand(3 * batch), torch.cat([text, null, null]),
        ).chunk(3)
        eps = (e_none + spec.condition_scale * (e_cond - e_none)
               + spec.text_scale * (e_cond_text - e_cond))
        x = scheduler.step(eps, t, x).prev_sample
    return x
