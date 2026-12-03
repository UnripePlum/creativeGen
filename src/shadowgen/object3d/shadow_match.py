"""Losses and metrics for reshaping an object so its shadow matches a target mask.

Contract
--------
``soft_iou_loss(shadow, target) -> scalar``: 1 - sum(s t) / sum(s + t - s t) on coverages in
[0, 1]. Chosen over per-pixel BCE because the target covers a few percent of the canvas: BCE's
average is dominated by the empty paper, so its gradient mostly says "no shadow anywhere", while
soft IoU is normalised by the union and is the same quantity we report (hard IoU).
``hard_iou(shadow, target, threshold) -> float``: IoU of the binarised shadow.
``anchor_loss(params, reference, weights) -> (scalar, terms)``: keeps a reshaped object close to
the stage-1 Gaussians, one term per weight key: ``means`` (squared distance, world units),
``scales`` (squared log-scale difference), ``opacities`` (squared difference of opacities).
Needs a one-to-one correspondence, i.e. the same Gaussian count (no densification while reshaping).
"""

from __future__ import annotations

from typing import Mapping

import torch

EPS = 1e-6


def soft_iou_loss(shadow: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    inter = (shadow * target).sum()
    union = (shadow + target - shadow * target).sum()
    return 1.0 - inter / (union + EPS)


@torch.no_grad()
def hard_iou(shadow: torch.Tensor, target: torch.Tensor, threshold: float) -> float:
    s, t = shadow > threshold, target > 0.5
    union = (s | t).sum()
    return float((s & t).sum() / union) if int(union) > 0 else float("nan")


def anchor_loss(params: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor],
                weights: Mapping[str, float]) -> tuple[torch.Tensor, dict[str, float]]:
    if params["means"].shape != reference["means"].shape:
        raise ValueError("anchor_loss needs the same Gaussians as the reference (densification must be off)")
    terms = {
        "means": (params["means"] - reference["means"]).pow(2).sum(-1).mean(),
        "scales": (params["scales"] - reference["scales"]).pow(2).sum(-1).mean(),
        "opacities": (torch.sigmoid(params["opacities"]) - torch.sigmoid(reference["opacities"])).pow(2).mean(),
    }
    total = sum(float(weights[k]) * v for k, v in terms.items())
    return total, {f"anchor_{k}": float(v.detach()) for k, v in terms.items()}
