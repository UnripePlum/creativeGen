"""Thin SDXL adapter over ``shadowgen.models.registry.SDXLBundle``: text conditioning, CFG noise
prediction, VAE encode/decode, and a DDIM scheduler built from the pinned scheduler config.

Contract
--------
``SDXLAdapter(bundle, resolution)``:
  ``text(prompt, negative) -> TextCond`` (both CLIP encoders, penultimate hidden states,
  pooled projection of encoder 2, size/crop micro-conditioning for an uncropped square image);
  ``eps_fn(cond, guidance_scale) -> EpsFn`` (classifier-free guidance, UNet in its own dtype);
  ``encode(image (3, H, W) in [0, 1]) -> (1, 4, H/8, W/8)`` (posterior mean, scaled);
  ``decode(z) -> (3, H, W) in [0, 1]``; ``scheduler()`` -> a fresh ``DDIMScheduler``;
  ``latent_factor`` = VAE downsampling factor.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from shadowgen.drawing.blended_loop import EpsFn


@dataclass(frozen=True)
class TextCond:
    embeds: torch.Tensor   # (2, 77, 2048): [negative, positive]
    pooled: torch.Tensor   # (2, 1280)
    time_ids: torch.Tensor  # (2, 6)


class SDXLAdapter:
    def __init__(self, bundle, resolution: int):
        self.b = bundle
        self.resolution = resolution
        self.device = bundle.unet.device
        self.latent_factor = 2 ** (len(bundle.vae.config.block_out_channels) - 1)

    @torch.no_grad()
    def _encode_one(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, pooled = [], None
        for tok, enc in ((self.b.tokenizer, self.b.text_encoder), (self.b.tokenizer_2, self.b.text_encoder_2)):
            ids = tok(
                text, padding="max_length", max_length=tok.model_max_length, truncation=True,
                return_tensors="pt",
            ).input_ids.to(self.device)
            out = enc(ids, output_hidden_states=True)
            hidden.append(out.hidden_states[-2])
            pooled = out[0]  # last encoder: CLIPTextModelWithProjection -> text_embeds
        return torch.cat(hidden, dim=-1), pooled

    def text(self, prompt: str, negative: str) -> TextCond:
        e_neg, p_neg = self._encode_one(negative)
        e_pos, p_pos = self._encode_one(prompt)
        r = self.resolution
        ids = torch.tensor([[r, r, 0, 0, r, r]], dtype=e_pos.dtype, device=self.device)
        return TextCond(torch.cat([e_neg, e_pos]), torch.cat([p_neg, p_pos]), ids.repeat(2, 1))

    def eps_fn(self, cond: TextCond, guidance_scale: float) -> EpsFn:
        unet = self.b.unet

        @torch.no_grad()
        def fn(x: torch.Tensor, t: int) -> torch.Tensor:
            xin = torch.cat([x, x]).to(unet.dtype)
            out = unet(
                xin, t, encoder_hidden_states=cond.embeds,
                added_cond_kwargs={"text_embeds": cond.pooled, "time_ids": cond.time_ids},
            ).sample.float()
            e_u, e_c = out.chunk(2)
            return e_u + guidance_scale * (e_c - e_u)

        return fn

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        vae = self.b.vae
        x = (image[None].to(self.device, vae.dtype) * 2 - 1)
        return vae.encode(x).latent_dist.mean.float() * vae.config.scaling_factor

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        vae = self.b.vae
        x = vae.decode((z / vae.config.scaling_factor).to(vae.dtype)).sample[0].float()
        return ((x + 1) / 2).clamp(0, 1)

    def scheduler(self):
        from diffusers import DDIMScheduler

        return DDIMScheduler.from_config(dict(self.b.scheduler_config))
