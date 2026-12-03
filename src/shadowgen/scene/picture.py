"""Assemble one paper picture from already-rasterised layers.

Contract
--------
``over(base, rgb, alpha)`` paints ``rgb`` where ``alpha`` (H, W) is set.
``outline(alpha, radius)`` is a thick edge of a coverage mask, as (3, H, W) black on white.
``content_window(image, margin_frac) -> (r0, r1, c0, c1)`` around non-white pixels.
``apply_window`` crops with that window. The same window keeps the three steps aligned.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def over(base: torch.Tensor, rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    a = alpha.unsqueeze(0)
    return base * (1 - a) + rgb * a


def outline(alpha: torch.Tensor, radius: int) -> torch.Tensor:
    if radius < 1:
        raise ValueError("radius must be >= 1")
    mask = (alpha > 0.4).float()
    eroded = -F.max_pool2d(-mask[None, None], 3, stride=1, padding=1)[0, 0]
    edge = (mask - eroded).clamp(0, 1)
    kernel = radius * 2 + 1
    edge = F.max_pool2d(edge[None, None], kernel, stride=1, padding=radius)[0, 0]
    return torch.ones(3, alpha.shape[0], alpha.shape[1]) * (1 - edge)


def content_window(image: torch.Tensor, margin_frac: float) -> tuple[int, int, int, int]:
    ink = (image < 0.985).any(dim=0)
    rows = torch.where(ink.any(dim=1))[0]
    cols = torch.where(ink.any(dim=0))[0]
    if len(rows) == 0:
        return (0, image.shape[1], 0, image.shape[2])
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    pad = int(margin_frac * max(r1 - r0, c1 - c0))
    height, width = image.shape[1], image.shape[2]
    return (max(0, r0 - pad), min(height, r1 + pad), max(0, c0 - pad), min(width, c1 + pad))


def apply_window(image: torch.Tensor, window: tuple[int, int, int, int]) -> torch.Tensor:
    r0, r1, c0, c1 = window
    return image[:, r0:r1, c0:c1]
