"""Automatic pixel-space compositing (course rule: compositing is pipeline code, never manual).

Images are (3, H, W) in [0, 1]; masks (1, H, W) in [0, 1].
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch


def _rgb(color: Sequence[float], like: torch.Tensor) -> torch.Tensor:
    return like.new_tensor(list(color)).view(3, 1, 1)


def white(size: int, device: torch.device | str) -> torch.Tensor:
    return torch.ones(3, size, size, device=device)


def paint(image: torch.Tensor, mask: torch.Tensor, color: Sequence[float]) -> torch.Tensor:
    return image * (1 - mask) + _rgb(color, image) * mask


def erase(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return paint(image, mask, (1.0, 1.0, 1.0))


def darken(image: torch.Tensor, coverage: torch.Tensor, gray: float) -> torch.Tensor:
    """Multiply by ``gray`` where covered (a cast shadow dims the paper and the ink alike)."""
    return image * (1 - (1 - gray) * coverage)


def composite(
    lines: torch.Tensor,
    shadow: torch.Tensor,
    footprint: torch.Tensor,
    shadow_gray: float,
    footprint_rgb: Sequence[float],
    object_rgb: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = darken(lines, shadow, shadow_gray)
    top = object_rgb if object_rgb is not None else _rgb(footprint_rgb, lines).expand_as(lines)
    return out * (1 - footprint) + top * footprint


def overlay_stroke(image: torch.Tensor, stroke: torch.Tensor, color: Sequence[float]) -> torch.Tensor:
    """Ink over an image: the darker of the two wins inside the stroke."""
    return torch.minimum(image, paint(image, stroke, color))
