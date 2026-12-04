"""The trained part: extra condition channels on the UNet input, plus low-rank adapters.

The condition latent is concatenated to the noisy latent (the input scheme of
InstructPix2Pix, Brooks et al., arXiv 2211.09800). The added input weights start at zero.

Contract
--------
``build(unet, spec) -> list[nn.Parameter]``
    Mutates a frozen SD2 UNet in place: widens ``conv_in`` by ``spec.condition_channels`` and
    injects adapters. Returns the trainable parameters (float32). Before training the UNet's
    output for any input equals the original UNet's output on the first four channels.
``save(unet, path) -> Path`` / ``load(unet, path)``
    One safetensors file with ``conv_in.weight``, ``conv_in.bias`` and the adapter weights.
    Saving is atomic. ``load`` expects a UNet already passed through ``build`` with the same spec.
``latest_checkpoint(directory) -> Path``  highest ``step-<n>.safetensors``.
"""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
from torch import nn

from shadowgen.shadowink import lora

CHECKPOINT_PATTERN = re.compile(r"step-(\d+)\.safetensors$")
CONV_KEYS = ("conv_in.weight", "conv_in.bias")


@dataclass(frozen=True)
class ModelSpec:
    lora_rank: int
    lora_alpha: float
    lora_targets: tuple[str, ...]
    condition_channels: int

    @staticmethod
    def from_mapping(m: Mapping) -> "ModelSpec":
        return ModelSpec(int(m["lora_rank"]), float(m["lora_alpha"]),
                         tuple(str(t) for t in m["lora_targets"]), int(m["condition_channels"]))


def build(unet: nn.Module, spec: ModelSpec) -> list[nn.Parameter]:
    old = unet.conv_in
    new = nn.Conv2d(old.in_channels + spec.condition_channels, old.out_channels,
                    old.kernel_size, old.stride, old.padding)
    new = new.to(device=old.weight.device, dtype=torch.float32)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, : old.in_channels].copy_(old.weight.float())
        new.bias.copy_(old.bias.float())
    unet.conv_in = new
    lora.inject(unet, spec.lora_rank, spec.lora_alpha, spec.lora_targets)
    trainable = [new.weight, new.bias, *lora.adapter_parameters(unet)]
    for p in trainable:
        p.requires_grad_(True)
    return trainable


def checkpoint_name(step: int) -> str:
    return f"step-{step:06d}.safetensors"


def save(unet: nn.Module, path: Path) -> Path:
    from safetensors.torch import save_file

    state = lora.adapter_state(unet)
    state["conv_in.weight"] = unet.conv_in.weight.detach().cpu()
    state["conv_in.bias"] = unet.conv_in.bias.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(fd)
    try:
        save_file(state, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def load(unet: nn.Module, path: Path) -> None:
    from safetensors.torch import load_file

    state = load_file(str(path))
    with torch.no_grad():
        for key in CONV_KEYS:
            getattr(unet.conv_in, key.split(".")[1]).copy_(state.pop(key))
    lora.load_adapter_state(unet, state)


def latest_checkpoint(directory: Path) -> Path:
    found = [(int(m.group(1)), p) for p in directory.glob("*.safetensors")
             if (m := CHECKPOINT_PATTERN.search(p.name))]
    if not found:
        raise FileNotFoundError(f"no checkpoint in {directory}")
    return max(found)[1]
