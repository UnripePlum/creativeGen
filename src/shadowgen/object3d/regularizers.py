"""Regularisers that favour opaque, compact Gaussians and a crisp silhouette.

Contract
--------
Each function returns a scalar tensor; ``total_regularization(params, alpha, spec, progress)``
sums them with weights from ``spec`` (keys: opacity_entropy, alpha_entropy, scale_l1,
start_progress). Weights are zero before ``start_progress`` so the shape can form first.
  * binary entropy of per-Gaussian opacity: pushes each Gaussian to fully opaque or
    transparent (transparent ones are then relocated by the MCMC strategy);
  * binary entropy of the rendered alpha: no semi-transparent haze around the silhouette;
  * L1 on scales (Kheradmand et al., 3DGS as MCMC, arXiv 2404.09591): small, compact Gaussians.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

EPS = 1e-6


def binary_entropy(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(EPS, 1 - EPS)
    return -(p * p.log() + (1 - p) * (1 - p).log()).mean()


def scale_l1(params: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return torch.exp(params["scales"]).mean()


def total_regularization(params: Mapping[str, torch.Tensor], alpha: torch.Tensor,
                         spec: Mapping[str, Any], progress: float) -> tuple[torch.Tensor, dict[str, float]]:
    if progress < float(spec["start_progress"]):
        return alpha.new_zeros(()), {}
    terms = {
        "opacity_entropy": binary_entropy(torch.sigmoid(params["opacities"])),
        "alpha_entropy": binary_entropy(alpha),
        "scale_l1": scale_l1(params),
    }
    total = sum(float(spec[k]) * v for k, v in terms.items())
    return total, {k: float(v.detach()) for k, v in terms.items()}
