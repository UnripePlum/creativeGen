"""The fruit's own colour left inside the fruit (write-up 2.4 table, poster table).

``subject_colour_share(picture, photo, family, subject_margin, violation_margin)`` -> float in [0, 1]:
the share of the subject region that shows the subject's own colour in the drawn picture.

- ``photo``: (3, h, w) float RGB in [0, 1], the photo before the light is mixed in, prepared as ``barpix_sample``
  prepares it (``stripes.faces.prepared_colour``). Subject region = its pixels showing the subject's colour by more than
  ``subject_margin`` (``wavebands.violation_map``), the same region ``barpix_sample`` logs.
- ``picture``: (3, H, W) float RGB in [0, 1], the saved picture. The region is resized to (H, W) (nearest).
- ``family``: the stroke family of the picture (``wavebands.FAMILIES`` index).

``table(rows)`` averages ``subject_colour_share`` per (fruit, stage) over its pictures.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image

from shadowgen.stripes.wavebands import violation_map, violations


def region_at(region: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(h, w) bool region resized to ``shape`` = (H, W) by nearest neighbour."""
    if region.shape == tuple(shape):
        return region
    im = Image.fromarray(region.astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(im) > 127


def subject_colour_share(picture: np.ndarray, photo: np.ndarray, family: int,
                         subject_margin: float, violation_margin: float) -> float:
    region = region_at(violation_map(photo, family, subject_margin), picture.shape[1:])
    return violations(picture, family, violation_margin, where=region)


@dataclass(frozen=True)
class Row:
    fruit: str
    stage: str
    share: float


def table(rows: Iterable[Row]) -> dict[tuple[str, str], tuple[float, int]]:
    """(fruit, stage) -> (mean share, number of pictures)."""
    got: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        got[(r.fruit, r.stage)].append(r.share)
    return {k: (float(np.mean(v)), len(v)) for k, v in got.items()}
