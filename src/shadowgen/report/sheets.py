"""Labelled contact sheets.

Contract
--------
``contact_sheet(grid, row_labels, col_labels, title, thumb_px) -> PIL.Image``: ``grid[r][c]`` is
an image path (or None for an empty cell); every image is resized to ``thumb_px`` square and
laid out with the row labels on the left and the column labels on top.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PIL import Image, ImageDraw, ImageFont

LABEL_W_FRAC = 0.6   # row-label column width as a fraction of thumb_px
HEADER_H_FRAC = 0.25  # header height (title + column labels) as a fraction of thumb_px
PAD = 4


def contact_sheet(
    grid: Sequence[Sequence[Optional[Path]]],
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    thumb_px: int,
) -> Image.Image:
    label_w, header_h = int(thumb_px * LABEL_W_FRAC), int(thumb_px * HEADER_H_FRAC)
    w = label_w + len(col_labels) * (thumb_px + PAD)
    h = header_h + len(row_labels) * (thumb_px + PAD)
    sheet = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((PAD, PAD), title, fill="black", font=font)
    for c, label in enumerate(col_labels):
        draw.text((label_w + c * (thumb_px + PAD) + PAD, header_h // 2), label, fill="black", font=font)
    for r, label in enumerate(row_labels):
        y = header_h + r * (thumb_px + PAD)
        draw.text((PAD, y + thumb_px // 2), label, fill="black", font=font)
        for c, path in enumerate(grid[r]):
            if path is None:
                continue
            with Image.open(path) as im:
                thumb = im.convert("RGB").resize((thumb_px, thumb_px), Image.LANCZOS)
            sheet.paste(thumb, (label_w + c * (thumb_px + PAD), y))
    return sheet
