"""Score distillation from Stable Diffusion 2 base.

Contract
--------
``ScoreDistillation.grad(latents, timesteps, cond) -> Tensor`` returns the gradient with respect
to the (B, 4, h, w) latents (no autograd through the UNet). Implementations:
  * ``SDSGuidance``: DreamFusion (Poole et al., arXiv 2209.14988)
        w(t) * (eps_u + s * (eps_y - eps_u) - eps)
  * ``BridgeGuidance``: McAllister et al., arXiv 2406.09417, Eq. "ours"
        w(t) * weight * (eps(x_t; y_tgt) - eps(x_t; y_src))
    where y_src is the base prompt with the high-quality descriptors dropped and a fixed artifact
    description appended. The paper runs SDS first and then switches (two-stage schedule);
    ``StagedGuidance`` expresses that. Its 3D setting lists s=100, w=1; we read that as both
    branches being CFG-guided with s, i.e. (eps_u + s(eps_tgt - eps_u)) - (eps_u + s(eps_src - eps_u))
    = s (eps_tgt - eps_src), so ``weight`` = s * w = 100. This is our interpretation.
``sample_timesteps(spec, progress, batch, generator)`` draws integer timesteps from a range whose
ends are linearly annealed in ``progress`` in [0, 1].
UNet runs in fp16; outputs are cast to fp32.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence

import torch


@dataclass(frozen=True)
class TextConditioning:
    target: torch.Tensor                  # (B, 77, D) per-view target prompt embeddings
    uncond: torch.Tensor                  # (B, 77, D)
    source: Optional[torch.Tensor] = None  # (B, 77, D) bridge source prompt embeddings


class ScoreDistillation(Protocol):
    def grad(self, latents: torch.Tensor, timesteps: torch.Tensor, cond: TextConditioning) -> torch.Tensor: ...


class NoisePredictor:
    """UNet epsilon prediction plus the forward-noising schedule of the SD2 scheduler config."""

    def __init__(self, unet: Any, scheduler_config: Mapping[str, Any], generator: torch.Generator):
        import diffusers

        prediction = scheduler_config.get("prediction_type", "epsilon")
        if prediction != "epsilon":
            raise ValueError(f"expected an epsilon-prediction UNet, got {prediction!r}")
        sched = diffusers.DDPMScheduler.from_config(dict(scheduler_config))
        self.unet = unet
        self.alphas_cumprod = sched.alphas_cumprod.to(unet.device, torch.float32)
        self.num_train_timesteps = int(sched.config.num_train_timesteps)
        self.generator = generator

    def noisy(self, latents: torch.Tensor, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn(latents.shape, generator=self.generator, device=latents.device)
        a = self.alphas_cumprod[timesteps].view(-1, 1, 1, 1)
        return a.sqrt() * latents + (1 - a).sqrt() * noise, noise

    @torch.no_grad()
    def eps(self, x_t: torch.Tensor, timesteps: torch.Tensor, embeddings: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """One batched UNet call for len(embeddings) conditionings of the same x_t."""
        k = len(embeddings)
        out = self.unet(
            x_t.repeat(k, 1, 1, 1).to(self.unet.dtype),
            timesteps.repeat(k),
            encoder_hidden_states=torch.cat(list(embeddings)).to(self.unet.dtype),
        ).sample.float()
        return list(out.chunk(k))

    def weight(self, timesteps: torch.Tensor, kind: str) -> torch.Tensor:
        if kind == "sigma2":
            return (1 - self.alphas_cumprod[timesteps]).view(-1, 1, 1, 1)
        if kind == "uniform":
            return torch.ones(len(timesteps), 1, 1, 1, device=timesteps.device)
        raise ValueError(f"unknown weighting {kind!r}")


class SDSGuidance:
    def __init__(self, predictor: NoisePredictor, guidance_scale: float, weighting: str):
        self.p, self.scale, self.weighting = predictor, guidance_scale, weighting

    def grad(self, latents: torch.Tensor, timesteps: torch.Tensor, cond: TextConditioning) -> torch.Tensor:
        x_t, noise = self.p.noisy(latents, timesteps)
        eps_u, eps_y = self.p.eps(x_t, timesteps, [cond.uncond, cond.target])
        return self.p.weight(timesteps, self.weighting) * (eps_u + self.scale * (eps_y - eps_u) - noise)


class BridgeGuidance:
    def __init__(self, predictor: NoisePredictor, weight: float, weighting: str):
        self.p, self.w, self.weighting = predictor, weight, weighting

    def grad(self, latents: torch.Tensor, timesteps: torch.Tensor, cond: TextConditioning) -> torch.Tensor:
        if cond.source is None:
            raise ValueError("bridge guidance needs source-prompt embeddings")
        x_t, _ = self.p.noisy(latents, timesteps)
        eps_tgt, eps_src = self.p.eps(x_t, timesteps, [cond.target, cond.source])
        return self.p.weight(timesteps, self.weighting) * self.w * (eps_tgt - eps_src)


@dataclass(frozen=True)
class StagedGuidance:
    stages: tuple[tuple[float, ScoreDistillation], ...]  # (start progress, guidance), ascending

    def at(self, progress: float) -> ScoreDistillation:
        active = self.stages[0][1]
        for start, g in self.stages:
            if progress >= start:
                active = g
        return active

    @property
    def needs_source(self) -> bool:
        return any(isinstance(g, BridgeGuidance) for _, g in self.stages)


def build_guidance(spec: Mapping[str, Any], predictor: NoisePredictor) -> StagedGuidance:
    """``spec`` keys: type ("sds" | "bridge"), guidance_scale, weighting, bridge.{switch_progress, weight}."""
    sds = SDSGuidance(predictor, float(spec["guidance_scale"]), spec["weighting"])
    if spec["type"] == "sds":
        return StagedGuidance(((0.0, sds),))
    if spec["type"] == "bridge":
        b = spec["bridge"]
        bridge = BridgeGuidance(predictor, float(b["weight"]), spec["weighting"])
        return StagedGuidance(((0.0, sds), (float(b["switch_progress"]), bridge)))
    raise ValueError(f"unknown guidance type {spec['type']!r}")


def sample_timesteps(spec: Mapping[str, Any], progress: float, batch: int, num_train: int,
                     generator: torch.Generator) -> torch.Tensor:
    """``spec`` keys: min_start, min_end, max_start, max_end (fractions of the train schedule)."""
    lo = float(spec["min_start"]) + (float(spec["min_end"]) - float(spec["min_start"])) * progress
    hi = float(spec["max_start"]) + (float(spec["max_end"]) - float(spec["max_start"])) * progress
    u = lo + (hi - lo) * torch.rand(batch, generator=generator)
    return (u * num_train).long().clamp(0, num_train - 1)


@torch.no_grad()
def encode_prompts(text_encoder: Any, tokenizer: Any, prompts: Sequence[str]) -> torch.Tensor:
    ids = tokenizer(list(prompts), padding="max_length", max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt").input_ids.to(text_encoder.device)
    return text_encoder(ids)[0]
