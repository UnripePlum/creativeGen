"""Crop and enlarge one area of a saved picture (write-up Figure 3, bottom). Crop and resize only.

``zoom_crop(img, box, scale)`` -> the ``box`` = (left, top, right, bottom) px area of ``img`` enlarged ``scale``
times by nearest neighbour, so every source pixel becomes a ``scale`` x ``scale`` block and no colour is mixed.
"""
from __future__ import annotations

from typing import Sequence

from PIL import Image


def zoom_crop(img: Image.Image, box: Sequence[int], scale: int) -> Image.Image:
    left, top, right, bottom = (int(v) for v in box)
    if not (0 <= left < right <= img.width and 0 <= top < bottom <= img.height):
        raise ValueError(f"box {tuple(box)} is outside the {img.width}x{img.height} picture")
    area = img.crop((left, top, right, bottom))
    return area.resize((area.width * int(scale), area.height * int(scale)), Image.NEAREST)
