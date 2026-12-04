"""Where to cut a generated photo so its subject is large in the frame, chosen by code from the photo.

``subject_box(region, spec)``: ``region`` = (H, W) bool, the pixels showing the subject's own colour
(``wavebands.violation_map``). Returns (left, top, right, bottom) as shares of the picture in [0, 1], a square
around the subject, or None when the region is empty. ``AutoCropSpec(fill, trim, min_side)``: the subject's longer
side takes ``fill`` of the square; ``trim`` = share of the region's pixels ignored at each end of each axis
(stray pixels); ``min_side`` = smallest square, as a share of the picture (keeps enough pixels to resize).
A square that would leave the picture is moved inside it; nothing is padded. Cropping is the only operation.

``view_of(path, size, tone_cfg, src, apply_cfg)`` -> ``View(box, cast, region)`` for one ``apply.faces`` entry
``{path, box, cast, crop}``: ``cast: auto`` = light from ``autocast.auto_cast``; ``crop: auto`` = ``box`` from
``subject_box`` (needs ``cast: auto``; settings in ``apply.auto_crop``), after which the light is chosen again
from the cut photo. ``region`` = subject region of the cut photo when ``apply.subject_margin`` is set.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .autocast import AutoCastSpec, auto_cast
from .faces import prepared_colour
from .wavebands import RED_FREE, violation_map


@dataclass(frozen=True)
class AutoCropSpec:
    fill: float
    trim: float
    min_side: float

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "AutoCropSpec":
        return cls(float(m["fill"]), float(m["trim"]), float(m["min_side"]))


@dataclass(frozen=True)
class View:
    box: tuple[int, int, int, int] | None       # px in the file, or None = whole picture
    cast: tuple | None                          # (colour, amount, family), or None = no light
    region: np.ndarray | None                   # (size, size) bool


def subject_box(region: np.ndarray, spec: AutoCropSpec) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        return None
    h, w = region.shape
    x0, x1 = np.quantile(xs, [spec.trim, 1 - spec.trim]) / w
    y0, y1 = np.quantile(ys, [spec.trim, 1 - spec.trim]) / h
    x1, y1 = x1 + 1 / w, y1 + 1 / h
    side = float(min(1.0, max(spec.min_side, max(x1 - x0, y1 - y0) / spec.fill)))
    left = float(np.clip((x0 + x1) / 2 - side / 2, 0.0, 1.0 - side))
    top = float(np.clip((y0 + y1) / 2 - side / 2, 0.0, 1.0 - side))
    return left, top, left + side, top + side


def view_of(path: Path, size: int, tone_cfg: Mapping, src: Mapping, apply_cfg: Mapping) -> View:
    box, cast, region = src.get("box"), src.get("cast"), None
    if cast == "auto":
        spec = AutoCastSpec.from_mapping(apply_cfg["auto_cast"])
        plain = prepared_colour(path, size, tone_cfg, box)
        cast = auto_cast(plain, spec)
        if src.get("crop") == "auto":
            crop = AutoCropSpec.from_mapping(apply_cfg["auto_crop"])
            found = subject_box(violation_map(plain, cast[2], float(crop_margin(apply_cfg))), crop)
            if found is not None:
                with Image.open(path) as im:
                    w, h = im.size
                box = (round(found[0] * w), round(found[1] * h), round(found[2] * w), round(found[3] * h))
                plain = prepared_colour(path, size, tone_cfg, box)
                cast = auto_cast(plain, spec)
        if "subject_margin" in apply_cfg:
            region = violation_map(plain, cast[2], float(apply_cfg["subject_margin"]))
    elif cast is not None:
        cast = (np.array(cast["colour"], dtype=np.float32), float(cast["amount"]), int(cast.get("family", RED_FREE)))
    return View(None if box is None else tuple(int(v) for v in box), cast, region)


def crop_margin(apply_cfg: Mapping) -> float:
    """How far past neutral a pixel must be to count as the subject when cutting (``auto_crop.margin``)."""
    return float(apply_cfg["auto_crop"]["margin"])
