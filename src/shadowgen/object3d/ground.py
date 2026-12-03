"""Rigid vertical shift so the object rests on the paper (z = 0).

Contract
--------
``ground_offset(params, opacity_threshold, quantile) -> float`` is the ``quantile`` of the z of
the lowest extent (mean_z - 2 * max std) over Gaussians whose opacity exceeds the threshold:
a robust floor that ignores a few stray Gaussians. ``apply_vertical_shift`` subtracts it in place.
"""

from __future__ import annotations

from typing import Mapping

import torch


@torch.no_grad()
def ground_offset(params: Mapping[str, torch.Tensor], opacity_threshold: float, quantile: float) -> float:
    opaque = torch.sigmoid(params["opacities"]) > opacity_threshold
    if not bool(opaque.any()):
        raise ValueError("no Gaussian is above the opacity threshold; cannot place the object")
    bottom = params["means"][opaque, 2] - 2.0 * torch.exp(params["scales"][opaque]).max(dim=-1).values
    return float(torch.quantile(bottom, quantile))


@torch.no_grad()
def apply_vertical_shift(params: Mapping[str, torch.Tensor], dz: float) -> None:
    params["means"][:, 2] -= dz
