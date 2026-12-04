"""Load an SDXL face picture as aligned, tone-stretched grey in [0, 1] (shared by the stripe scripts).

``prepared_face(path, size, tone_cfg, align_cfg) -> (size, size) float32``; ``tone_cfg`` keys lo_pct, hi_pct,
gamma; ``align_cfg`` keys top_frac, width_frac, backdrop (see ``encode.align``).
``prepared_colour(path, size, tone_cfg) -> (3, size, size) float32``: the whole picture in colour, one percentile
stretch and gamma shared by the three channels (keeps the hues); optional ``tone_cfg["saturation"]`` scales each
pixel's distance from its own grey (1 = unchanged), so skin sets clearly different R, G and B bar widths.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image

from shadowgen.stripes.encode import align, tone


def prepared_face(path: Path, size: int, tone_cfg: Mapping, align_cfg: Mapping) -> np.ndarray:
    g = np.asarray(Image.open(path).convert("L").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
    g = align(g, size, align_cfg["top_frac"], align_cfg["width_frac"], align_cfg["backdrop"])
    return tone(g, tone_cfg["lo_pct"], tone_cfg["hi_pct"], tone_cfg["gamma"])


def _toned(c: np.ndarray, tone_cfg: Mapping) -> np.ndarray:
    lo, hi = np.percentile(c, [tone_cfg["lo_pct"], tone_cfg["hi_pct"]])
    c = np.clip((c - lo) / max(hi - lo, 1e-6), 0.0, 1.0) ** tone_cfg["gamma"]
    grey = c.mean(2, keepdims=True)
    return np.clip(grey + float(tone_cfg.get("saturation", 1.0)) * (c - grey), 0.0, 1.0).transpose(2, 0, 1)


def prepared_colour(path: Path, size: int, tone_cfg: Mapping, box=None) -> np.ndarray:
    """``box`` = (left, top, right, bottom) px cropped from the file before the resize (crop and resize only)."""
    im = Image.open(path).convert("RGB")
    im = im if box is None else im.crop(tuple(int(v) for v in box))
    return _toned(np.asarray(im.resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0, tone_cfg)


def placed_colour(path: Path, size: int, tone_cfg: Mapping, scale: float, x: float, y: float,
                  backdrop: float = 1.0) -> np.ndarray:
    """The photo with its proportions kept, its longer side ``scale`` of the frame, on a plain ``backdrop`` grey.

    ``x``, ``y`` in [0, 1] place it in the room left over (0.5 = centred). For training photos that are cut tight
    around the object (the object must not always fill the frame). Same tone step as ``prepared_colour``.
    """
    im = Image.open(path).convert("RGB")
    k = scale * size / max(im.size)
    w, h = max(1, round(im.width * k)), max(1, round(im.height * k))
    canvas = Image.new("RGB", (size, size), (round(255 * backdrop),) * 3)
    canvas.paste(im.resize((w, h), Image.LANCZOS), (round(x * (size - w)), round(y * (size - h))))
    return _toned(np.asarray(canvas, dtype=np.float32) / 255.0, tone_cfg)
