"""Contact sheet whose cells are image pairs (e.g. composite | lines-only).

Contract
--------
``pair_sheet(grid, row_labels, col_labels, title, thumb_px) -> PIL.Image``: ``grid[r][c]`` is a
tuple of image paths shown side by side (or None for an empty cell); each image is resized to
``thumb_px`` square. Row labels sit above each row, column labels above the first row.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PIL import Image, ImageDraw, ImageFont

PAD = 6
LABEL_H = 16


def pair_sheet(
    grid: Sequence[Sequence[Optional[Sequence[Path]]]],
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    thumb_px: int,
) -> Image.Image:
    n_img = max((len(c) for row in grid for c in row if c), default=1)
    cell_w = n_img * thumb_px + (n_img - 1) * 2
    w = len(col_labels) * (cell_w + PAD) + PAD
    h = 2 * LABEL_H + len(row_labels) * (thumb_px + LABEL_H + PAD) + PAD
    sheet = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((PAD, 2), title, fill="black", font=font)
    for c, label in enumerate(col_labels):
        draw.text((PAD + c * (cell_w + PAD), LABEL_H + 2), label, fill="black", font=font)
    for r, label in enumerate(row_labels):
        y = 2 * LABEL_H + r * (thumb_px + LABEL_H + PAD)
        draw.text((PAD, y), label, fill="black", font=font)
        for c, cell in enumerate(grid[r]):
            if not cell:
                continue
            for k, path in enumerate(cell):
                with Image.open(path) as im:
                    thumb = im.convert("RGB").resize((thumb_px, thumb_px), Image.LANCZOS)
                sheet.paste(thumb, (PAD + c * (cell_w + PAD) + k * (thumb_px + 2), y + LABEL_H))
    return sheet
