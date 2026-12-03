"""Densification / pruning via gsplat's MCMC strategy (Kheradmand et al., arXiv 2404.09591).

Why MCMC rather than the default 3DGS strategy: the default strategy grows Gaussians where the
accumulated screen-space gradient exceeds a fixed threshold, but score-distillation gradients are
noise-dominated, so the growth rate is unpredictable and the count has no hard cap. MCMC keeps a
hard ``cap_max`` (bounded memory), grows by a fixed 5% per refinement, and instead of deleting
transparent Gaussians it relocates them onto opaque ones, which suits the opacity-entropy
regulariser that drives Gaussians to either opaque or transparent.

Contract
--------
``build_strategy(spec) -> MCMCStrategy``; ``spec`` keys mirror the MCMCStrategy fields.
``make_optimizers(params, lrs) -> dict`` builds one Adam per parameter key (gsplat's convention).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from gsplat.strategy import MCMCStrategy

STRATEGY_FIELDS = ("cap_max", "noise_lr", "refine_start_iter", "refine_stop_iter", "refine_every", "min_opacity")


def build_strategy(spec: Mapping[str, Any]) -> MCMCStrategy:
    if spec["name"] != "mcmc":
        raise ValueError(f"only the MCMC strategy is wired up, got {spec['name']!r}")
    return MCMCStrategy(**{k: spec[k] for k in STRATEGY_FIELDS}, verbose=False)


def make_optimizers(params: torch.nn.ParameterDict, lrs: Mapping[str, float]) -> dict[str, torch.optim.Optimizer]:
    return {k: torch.optim.Adam([{"params": [params[k]], "lr": float(lrs[k]), "name": k}], eps=1e-15)
            for k in params.keys()}


def means_lr(start: float, end: float, progress: float) -> float:
    """Log-linear decay of the position learning rate."""
    return float(start * (end / start) ** min(max(progress, 0.0), 1.0))
