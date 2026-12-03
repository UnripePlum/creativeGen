"""Ink detection: how strongly a pixel reads as black pen ink.

Contract
--------
``luminance(image (3, H, W)) -> (1, H, W)`` (Rec. 601 weights).
``ink_strength(lum, center, softness) -> (1, H, W)`` in [0, 1]:
1 - smoothstep(center - softness/2, center + softness/2, lum); a hard threshold at ``center``
when ``softness`` is 0. Dark -> 1, light -> 0.
``softness_at(spec, progress)``: linear schedule from ``softness_start`` to ``softness_end``.
"""
from __future__ import annotations

import torch

from shadowgen.drawing.constrained_types import InkSpec

REC601 = (0.299, 0.587, 0.114)


def luminance(image: torch.Tensor) -> torch.Tensor:
    w = image.new_tensor(REC601).view(3, 1, 1)
    return (image * w).sum(0, keepdim=True)


def ink_strength(lum: torch.Tensor, center: float, softness: float) -> torch.Tensor:
    if softness <= 0:
        return (lum < center).to(lum.dtype)
    u = ((lum - (center - softness / 2)) / softness).clamp(0, 1)
    return 1 - u * u * (3 - 2 * u)


def softness_at(spec: InkSpec, progress: float) -> float:
    p = min(max(progress, 0.0), 1.0)
    return spec.softness_start + (spec.softness_end - spec.softness_start) * p
