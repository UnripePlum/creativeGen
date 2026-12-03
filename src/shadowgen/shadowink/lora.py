"""Low-rank adapters for linear layers (Hu et al., LoRA, arXiv 2106.09685), written here.

Contract
--------
``inject(module, rank, alpha, targets) -> list[str]``
    Replaces every ``nn.Linear`` whose qualified name ends with one of ``targets`` by a
    ``LoRALinear`` around it and returns the replaced names. The wrapped layer stays frozen.
    ``up`` starts at zero, so the module's output is unchanged until training.
``adapter_state(module) -> dict[str, Tensor]`` / ``load_adapter_state(module, state)``
    Only the adapter weights, keyed ``<layer name>.down`` / ``<layer name>.up``. Loading raises
    on a missing or unexpected key.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.down = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        out = self.base(x)
        delta = nn.functional.linear(nn.functional.linear(x.to(self.down.dtype), self.down), self.up)
        return out + (self.scale * delta).to(out.dtype)


def inject(module: nn.Module, rank: int, alpha: float, targets: Sequence[str]) -> list[str]:
    names = [
        name for name, child in module.named_modules()
        if isinstance(child, nn.Linear) and any(name.endswith(t) for t in targets)
    ]
    for name in names:
        parent_name, _, leaf = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, leaf, LoRALinear(getattr(parent, leaf), rank, alpha))
    return names


def _adapters(module: nn.Module) -> dict[str, LoRALinear]:
    return {name: child for name, child in module.named_modules() if isinstance(child, LoRALinear)}


def adapter_parameters(module: nn.Module) -> list[nn.Parameter]:
    return [p for layer in _adapters(module).values() for p in (layer.down, layer.up)]


def adapter_state(module: nn.Module) -> dict[str, torch.Tensor]:
    state = {}
    for name, layer in _adapters(module).items():
        state[f"{name}.down"] = layer.down.detach().cpu()
        state[f"{name}.up"] = layer.up.detach().cpu()
    return state


def load_adapter_state(module: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    layers = _adapters(module)
    expected = {f"{name}.{part}" for name in layers for part in ("down", "up")}
    if expected != set(state):
        missing, extra = sorted(expected - set(state))[:3], sorted(set(state) - expected)[:3]
        raise ValueError(f"adapter keys do not match: missing {missing}, unexpected {extra}")
    with torch.no_grad():
        for name, layer in layers.items():
            layer.down.copy_(state[f"{name}.down"])
            layer.up.copy_(state[f"{name}.up"])
