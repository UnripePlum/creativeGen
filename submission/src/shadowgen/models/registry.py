"""The single place that loads pretrained generative weights.

Contract
--------
``load_sdxl(cfg) -> SDXLBundle`` and ``load_sd2(cfg) -> SD2Bundle`` load each component of
the configured repo at its pinned revision, strictly from the local Hugging Face cache
(``local_files_only=True``; run ``scripts/download_models.py`` first), with the per-component
variant/dtype from config, onto ``cfg.device``, in eval mode with gradients disabled.
A repo id outside ``cfg.models.allowed_repos`` raises ``DisallowedModelError`` before any
heavy import or file access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from shadowgen.config import Config, ModelConfig
from shadowgen.models.allowlist import DisallowedModelError, ensure_allowed

__all__ = ["SDXLBundle", "SD2Bundle", "load_sdxl", "load_sd2", "DisallowedModelError"]


@dataclass(frozen=True)
class SDXLBundle:
    unet: Any  # diffusers.UNet2DConditionModel
    vae: Any  # diffusers.AutoencoderKL
    text_encoder: Any  # transformers.CLIPTextModel
    text_encoder_2: Any  # transformers.CLIPTextModelWithProjection
    tokenizer: Any  # transformers.CLIPTokenizer
    tokenizer_2: Any  # transformers.CLIPTokenizer
    scheduler_config: Mapping[str, Any]


@dataclass(frozen=True)
class SD2Bundle:
    unet: Any
    vae: Any
    text_encoder: Any
    tokenizer: Any
    scheduler_config: Mapping[str, Any]


def load_sdxl(cfg: Config) -> SDXLBundle:
    m = cfg.models.sdxl
    ensure_allowed(m, cfg.models)
    return SDXLBundle(
        unet=_load_component(m, "unet", cfg.device),
        vae=_load_component(m, "vae", cfg.device),
        text_encoder=_load_component(m, "text_encoder", cfg.device),
        text_encoder_2=_load_component(m, "text_encoder_2", cfg.device),
        tokenizer=_load_tokenizer(m, "tokenizer"),
        tokenizer_2=_load_tokenizer(m, "tokenizer_2"),
        scheduler_config=_load_scheduler_config(m),
    )


def load_sd2(cfg: Config) -> SD2Bundle:
    m = cfg.models.sd2
    ensure_allowed(m, cfg.models)
    return SD2Bundle(
        unet=_load_component(m, "unet", cfg.device),
        vae=_load_component(m, "vae", cfg.device),
        text_encoder=_load_component(m, "text_encoder", cfg.device),
        tokenizer=_load_tokenizer(m, "tokenizer"),
        scheduler_config=_load_scheduler_config(m),
    )


# --------------------------------------------------------------------------- internals


def _component_class(name: str) -> Any:
    import diffusers
    import transformers

    classes = {
        "unet": diffusers.UNet2DConditionModel,
        "vae": diffusers.AutoencoderKL,
        "text_encoder": transformers.CLIPTextModel,
        "text_encoder_2": transformers.CLIPTextModelWithProjection,
    }
    return classes[name]


def _load_component(m: ModelConfig, name: str, device: str) -> Any:
    import torch

    comp = m.components[name]
    model = _component_class(name).from_pretrained(
        m.repo_id,
        subfolder=name,
        revision=m.revision,
        variant=comp.variant,
        torch_dtype=getattr(torch, comp.dtype),
        use_safetensors=True,
        local_files_only=True,
    )
    model = model.to(device=device, dtype=getattr(torch, comp.dtype))
    model.eval()
    model.requires_grad_(False)
    return model


def _load_tokenizer(m: ModelConfig, subfolder: str) -> Any:
    import transformers

    return transformers.CLIPTokenizer.from_pretrained(
        m.repo_id, subfolder=subfolder, revision=m.revision, local_files_only=True
    )


def _load_scheduler_config(m: ModelConfig) -> Mapping[str, Any]:
    import diffusers

    config = diffusers.DDPMScheduler.load_config(
        m.repo_id, subfolder="scheduler", revision=m.revision, local_files_only=True
    )
    return dict(config)
