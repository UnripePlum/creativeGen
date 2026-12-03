"""Ink that a cast shadow cannot supply: an eye, a beak, and two feet.

Contract
--------
``paint_tip_marks(image, shadow, obj, spec) -> uint8 image``.
``image`` is H×W×3 uint8. ``shadow`` and ``obj`` are H×W bool.
``spec`` keys, each a fraction of the shadow's bbox height: eye_frac, inset_frac,
beak_frac, foot_frac, toe_frac.

The eye sits on the shadow, inset from the tip farthest from the object.
The beak starts at that tip and points away from the object.
The feet drop from the bottom of the shadow near its middle.
The input image is not modified.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw

_INK = (22, 18, 16)


def paint_tip_marks(
    image: np.ndarray, shadow: np.ndarray, obj: np.ndarray, spec: Mapping[str, float]
) -> np.ndarray:
    """Eye and beak at the far tip of the shadow. Two feet under the belly."""
    visible = shadow & ~obj
    if int(visible.sum()) < 80:
        visible = shadow
    ys, xs = np.where(visible)
    if len(ys) == 0:
        return image.copy()
    pts = np.stack([ys.astype(np.float64), xs.astype(np.float64)], axis=1)
    center = pts.mean(axis=0)
    origin = _centroid(obj) if obj.any() else center
    tip = pts[((pts - origin) ** 2).sum(axis=1).argmax()]
    direction = tip - center
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return image.copy()
    direction = direction / norm
    height = max(1.0, float(ys.max() - ys.min()))
    eye_r = max(4, int(float(spec["eye_frac"]) * height))
    eye = _on_mask(visible, tip - direction * float(spec["inset_frac"]) * height, direction, eye_r)
    canvas = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(canvas)
    draw.ellipse([eye[1] - eye_r, eye[0] - eye_r, eye[1] + eye_r, eye[0] + eye_r], fill=_INK)
    _beak(draw, tip, direction, float(spec["beak_frac"]) * height, eye_r)
    _feet(draw, pts, center, height, spec)
    return np.asarray(canvas)


def _centroid(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask)
    return np.array([ys.mean(), xs.mean()], dtype=np.float64)


def _on_mask(mask: np.ndarray, point: np.ndarray, direction: np.ndarray, eye_r: int) -> np.ndarray:
    step = max(1.0, eye_r * 0.35)
    here = point.astype(np.float64)
    for _ in range(48):
        row, col = int(round(here[0])), int(round(here[1]))
        if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1] and mask[row, col]:
            return here
        here = here - direction * step
    return here


def _beak(draw: ImageDraw.ImageDraw, tip: np.ndarray, direction: np.ndarray, length: float, eye_r: int) -> None:
    side = np.array([-direction[1], direction[0]])
    end = tip + direction * length
    half = max(3.0, eye_r * 0.7)
    draw.polygon(
        [
            (tip[1] + side[1] * half, tip[0] + side[0] * half),
            (end[1], end[0]),
            (tip[1] - side[1] * half, tip[0] - side[0] * half),
        ],
        fill=_INK,
    )


def _feet(draw: ImageDraw.ImageDraw, pts: np.ndarray, center: np.ndarray, height: float, spec: Mapping[str, float]) -> None:
    width = max(1.0, float(pts[:, 1].max() - pts[:, 1].min()))
    belly = pts[np.abs(pts[:, 1] - center[1]) < 0.28 * width]
    if len(belly) == 0:
        belly = pts
    ground = float(belly[:, 0].max())
    band = belly[np.abs(belly[:, 0] - ground) <= 4]
    if len(band) == 0:
        band = belly
    left, right = float(band[:, 1].min()), float(band[:, 1].max())
    if right - left < 8:
        mid = (left + right) / 2
        left, right = mid - 10, mid + 10
    drop = float(spec["foot_frac"]) * height
    toe = float(spec["toe_frac"]) * height
    thick = max(3, int(height / 70))
    for frac, sign in ((0.32, -1.0), (0.68, 1.0)):
        fx = left + frac * (right - left)
        draw.line([(fx, ground - 2), (fx, ground + drop)], fill=_INK, width=thick)
        draw.line([(fx, ground + drop), (fx + sign * toe, ground + drop + toe * 0.6)], fill=_INK, width=thick)
