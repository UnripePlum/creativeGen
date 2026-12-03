"""Tensor <-> PNG helpers. Images are (3, H, W) or (1, H, W) floats in [0, 1]."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def to_pil(image: torch.Tensor) -> Image.Image:
    x = (image.detach().clamp(0, 1) * 255).round().byte().cpu()
    if x.shape[0] == 1:
        return Image.fromarray(x[0].numpy(), mode="L")
    return Image.fromarray(x.permute(1, 2, 0).numpy(), mode="RGB")


def save_png(image: torch.Tensor, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    to_pil(image).save(path)
    return path


def load_png(path: Path, channels: int) -> torch.Tensor:
    """Read a PNG as (channels, H, W) float in [0, 1]; ``channels`` is 1 (gray) or 3 (RGB)."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L" if channels == 1 else "RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr.copy())
    return t[None] if channels == 1 else t.permute(2, 0, 1)


def save_resized_jpeg(src: Path, dst: Path, size_px: int, quality: int) -> Path:
    """Square resize (crop/resize-only post-processing) and save as JPEG."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im.convert("RGB").resize((size_px, size_px), Image.LANCZOS).save(dst, quality=quality)
    return dst
