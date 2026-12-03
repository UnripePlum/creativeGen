"""Circles from a team-drawn sketch (or a config list) and the soft masks the region sampler uses.

Contract
--------
``Circle(cx, cy, r)``: centre and radius in [0, 1] image units (x right, y down; r relative to the side).
``circles_from_config(items) -> list[Circle]``: items are mappings with ``cx``, ``cy``, ``r``.
``circles_from_png(path, work_px=256, dark=0.5, min_area_frac=0.0005) -> list[Circle]``: each dark
connected blob (a filled disc or a drawn ring) becomes the circle around its bounding box, sorted
left to right. ``dark`` is the luminance threshold in [0, 1].
``circle_mask(circles, size, feather_frac) -> (1, size, size)`` in [0, 1]: union of discs, edges
blurred over ``feather_frac`` x size pixels. ``draw_circles(circles, size) -> PIL.Image`` for previews.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    r: float


def circles_from_config(items: Iterable[Mapping[str, Any]]) -> list[Circle]:
    return [Circle(float(m["cx"]), float(m["cy"]), float(m["r"])) for m in items]


def _blobs(dark: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """4-connected components of a boolean grid as (x0, y0, x1, y1, area)."""
    h, w = dark.shape
    seen = np.zeros_like(dark, dtype=bool)
    out = []
    for y in range(h):
        for x in range(w):
            if not dark[y, x] or seen[y, x]:
                continue
            q, seen[y, x] = deque([(y, x)]), True
            x0 = x1 = x
            y0 = y1 = y
            area = 0
            while q:
                cy, cx = q.popleft()
                area += 1
                x0, x1, y0, y1 = min(x0, cx), max(x1, cx), min(y0, cy), max(y1, cy)
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and dark[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
            out.append((x0, y0, x1, y1, area))
    return out


def circles_from_png(path: Path, work_px: int = 256, dark: float = 0.5,
                     min_area_frac: float = 0.0005) -> list[Circle]:
    im = Image.open(path).convert("L")
    k = 2 * max(1, im.width // work_px) + 1          # thicken thin pen lines so shrinking keeps them
    im = im.filter(ImageFilter.MinFilter(k)).resize((work_px, work_px), Image.BILINEAR)
    grid = np.asarray(im, dtype=np.float32) / 255.0 < dark
    out = []
    for x0, y0, x1, y1, area in _blobs(grid):
        if area < min_area_frac * work_px * work_px:
            continue
        w, h = x1 - x0 + 1, y1 - y0 + 1
        out.append(Circle((x0 + w / 2) / work_px, (y0 + h / 2) / work_px, max(w, h) / 2 / work_px))
    return sorted(out, key=lambda c: c.cx)


def draw_circles(circles: Iterable[Circle], size: int, outline: bool = False) -> Image.Image:
    im = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(im)
    for c in circles:
        box = [(c.cx - c.r) * size, (c.cy - c.r) * size, (c.cx + c.r) * size, (c.cy + c.r) * size]
        if outline:
            d.ellipse(box, outline=255, width=max(2, size // 200))
        else:
            d.ellipse(box, fill=255)
    return im


def circle_mask(circles: Iterable[Circle], size: int, feather_frac: float) -> torch.Tensor:
    im = draw_circles(circles, size)
    if feather_frac > 0:
        im = im.filter(ImageFilter.GaussianBlur(feather_frac * size))
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)[None]
