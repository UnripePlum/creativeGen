"""Binary-mask morphology and latent-space downsampling. Masks are (1, H, W) floats in {0, 1}."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from shadowgen.scene.shadow import disk_kernel


def dilate(mask: torch.Tensor, radius_px: float) -> torch.Tensor:
    if radius_px <= 0:
        return mask
    k = disk_kernel(radius_px, device=mask.device)
    return (F.conv2d(mask[None].float(), k, padding=k.shape[-1] // 2)[0] > 0).float()


def erode(mask: torch.Tensor, radius_px: float) -> torch.Tensor:
    return 1.0 - dilate(1.0 - mask, radius_px)


def outline(mask: torch.Tensor, width_px: float) -> torch.Tensor:
    """Stroke of total width ``width_px`` centred on the mask boundary."""
    half = width_px / 2
    return (dilate(mask, half) - erode(mask, half)).clamp(0, 1)


def to_latent(mask: torch.Tensor, factor: int, threshold: float) -> torch.Tensor:
    """(1, H, W) -> (1, H/factor, W/factor): a cell is known if its mean coverage >= threshold."""
    return (F.avg_pool2d(mask[None].float(), factor)[0] >= threshold).float()
