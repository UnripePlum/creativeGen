"""Review sheet for hidden-image candidates: each picture at view size next to two shrunk copies.

Contract
--------
``preview(items, view_px, thumb_px, small_px, cols) -> PIL.Image``; ``items`` is a list of
(label, path). Resizing only; the pictures themselves are not changed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw

PAD, LABEL_H = 16, 22


def preview(items: Sequence[tuple[str, Path]], view_px: int, thumb_px: int, small_px: int, cols: int) -> Image.Image:
    cw = view_px + PAD + thumb_px + PAD
    rh = LABEL_H + view_px + PAD
    rows = max(1, -(-len(items) // cols))
    out = Image.new("RGB", (PAD + cols * cw, PAD + rows * rh), "white")
    d = ImageDraw.Draw(out)
    for i, (label, path) in enumerate(items):
        im = Image.open(path).convert("RGB")
        x, y = PAD + (i % cols) * cw, PAD + (i // cols) * rh
        d.text((x, y + 4), label, fill="black")
        out.paste(im.resize((view_px, view_px), Image.LANCZOS), (x, y + LABEL_H))
        out.paste(im.resize((thumb_px, thumb_px), Image.LANCZOS), (x + view_px + PAD, y + LABEL_H))
        out.paste(im.resize((small_px, small_px), Image.LANCZOS), (x + view_px + PAD, y + LABEL_H + thumb_px + PAD))
    return out
