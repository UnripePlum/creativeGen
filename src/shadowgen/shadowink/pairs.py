"""Human sketch strokes -> (condition, target) training pair.

Contract
--------
A stroke is a float array (N, 2) of xy points. A sketch is a list of strokes.

``closed_area(stroke, close_frac) -> float``
    Polygon area when the stroke ends within ``close_frac`` of its bounding-box diagonal from
    where it began, else 0.
``split_body(strokes, spec) -> (body, marks) | None``
    ``body``: indices of the closed strokes that form the body (the largest closed stroke and
    every closed stroke at least ``body_keep_ratio`` of its area whose box overlaps it).
    ``marks``: every other stroke. None when there is no closed stroke or fewer than
    ``min_marks`` strokes remain.
``render_pair(strokes, spec, rng) -> Pair | None``
    Applies a random stretch / rotation / mirror / placement, then draws
      condition: paper, gray body blob, optional lighter occluder (disc or ellipse) at one end of the blob
      target:    the condition plus the mark strokes in ink (none inside the occluder)
    Both are uint8 (size, size). None when the sketch is rejected: no body, the body's share
    of the canvas outside ``[min_body_share, max_body_share]``, more than ``max_marks`` mark
    strokes, marks longer in total than ``max_mark_length`` canvas sides, or more than
    ``max_inside_frac`` of the ink lying on the body. The last three keep the target close to
    "a few lines outside the shadow". ``blob_blur`` softens the body's edge like a cast shadow.

The same seed gives the same pair. Nothing is cached.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Stroke = np.ndarray


@dataclass(frozen=True)
class PairSpec:
    size: int
    supersample: int
    paper: float
    shadow_gray: float
    occluder_gray: float
    ink: float
    line_width: tuple[float, float]          # px at ``size``
    close_frac: float
    body_keep_ratio: float
    min_marks: int
    max_marks: int
    max_mark_length: float                   # total ink length / canvas side
    max_inside_frac: float                   # share of the ink that lies on the body
    blob_blur: tuple[float, float]           # gaussian radius in px at ``size``; (0, 0) = hard edge
    min_body_share: float
    max_body_share: float
    fill_frac: tuple[float, float]           # longest side of the sketch / canvas side
    stretch: tuple[float, float]             # scale along one random axis
    rotate_deg: float                        # uniform in [-rotate_deg, rotate_deg]
    mirror_prob: float
    occluder_prob: float
    occluder_radius_frac: tuple[float, float]
    occluder_aspect: tuple[float, float]     # width / height of the occluder; (1, 1) = disc

    @staticmethod
    def from_mapping(m: Mapping) -> "PairSpec":
        pair = lambda key: (float(m[key][0]), float(m[key][1]))  # noqa: E731
        return PairSpec(
            size=int(m["size"]),
            supersample=int(m["supersample"]),
            paper=float(m["paper"]),
            shadow_gray=float(m["shadow_gray"]),
            occluder_gray=float(m["occluder_gray"]),
            ink=float(m["ink"]),
            line_width=pair("line_width"),
            close_frac=float(m["close_frac"]),
            body_keep_ratio=float(m["body_keep_ratio"]),
            min_marks=int(m["min_marks"]),
            max_marks=int(m["max_marks"]),
            max_mark_length=float(m["max_mark_length"]),
            max_inside_frac=float(m["max_inside_frac"]),
            blob_blur=pair("blob_blur"),
            min_body_share=float(m["min_body_share"]),
            max_body_share=float(m["max_body_share"]),
            fill_frac=pair("fill_frac"),
            stretch=pair("stretch"),
            rotate_deg=float(m["rotate_deg"]),
            mirror_prob=float(m["mirror_prob"]),
            occluder_prob=float(m["occluder_prob"]),
            occluder_radius_frac=pair("occluder_radius_frac"),
            occluder_aspect=pair("occluder_aspect"),
        )


@dataclass(frozen=True)
class Pair:
    condition: np.ndarray   # uint8 (size, size)
    target: np.ndarray      # uint8 (size, size)


def _box(stroke: Stroke) -> tuple[float, float, float, float]:
    return float(stroke[:, 0].min()), float(stroke[:, 1].min()), float(stroke[:, 0].max()), float(stroke[:, 1].max())


def closed_area(stroke: Stroke, close_frac: float) -> float:
    if len(stroke) < 4:
        return 0.0
    stroke = np.asarray(stroke, np.float64)
    x0, y0, x1, y1 = _box(stroke)
    diagonal = float(np.hypot(x1 - x0, y1 - y0))
    if diagonal <= 0 or float(np.linalg.norm(stroke[0] - stroke[-1])) > close_frac * diagonal:
        return 0.0
    x, y = stroke[:, 0], stroke[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _overlap(a: Stroke, b: Stroke) -> bool:
    ax0, ay0, ax1, ay1 = _box(a)
    bx0, by0, bx1, by1 = _box(b)
    return ax0 <= bx1 and bx0 <= ax1 and ay0 <= by1 and by0 <= ay1


def split_body(strokes: Sequence[Stroke], spec: PairSpec) -> Optional[tuple[list[int], list[int]]]:
    areas = [closed_area(s, spec.close_frac) for s in strokes]
    if not areas or max(areas) <= 0:
        return None
    largest = int(np.argmax(areas))
    body = [
        i for i, area in enumerate(areas)
        if i == largest
        or (area >= spec.body_keep_ratio * areas[largest] and _overlap(strokes[i], strokes[largest]))
    ]
    marks = [i for i in range(len(strokes)) if i not in body]
    if not (spec.min_marks <= len(marks) <= spec.max_marks):
        return None
    return body, marks


def _transform(strokes: Sequence[Stroke], spec: PairSpec, rng: np.random.Generator) -> list[Stroke]:
    """Stretch along a random axis, rotate, mirror, then fit into the canvas at a random place."""
    axis = rng.uniform(0, np.pi)
    c, s = np.cos(axis), np.sin(axis)
    to_axis = np.array([[c, s], [-s, c]])
    stretch = to_axis.T @ np.diag([rng.uniform(*spec.stretch), 1.0]) @ to_axis
    angle = np.deg2rad(rng.uniform(-spec.rotate_deg, spec.rotate_deg))
    rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    mirror = np.diag([-1.0 if rng.random() < spec.mirror_prob else 1.0, 1.0])
    matrix = rotate @ stretch @ mirror
    moved = [np.asarray(s, np.float64) @ matrix.T for s in strokes]
    points = np.concatenate(moved)
    low, high = points.min(axis=0), points.max(axis=0)
    span = float(max(high - low))
    if span <= 0:
        return moved
    scale = rng.uniform(*spec.fill_frac) * spec.size / span
    extent = (high - low) * scale
    offset = np.array([rng.uniform(0, max(spec.size - extent[0], 1e-6)),
                       rng.uniform(0, max(spec.size - extent[1], 1e-6))])
    return [(s - low) * scale + offset for s in moved]


def _extremity(mask: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """One end of the blob along its principal axis (the object stands at an end of its shadow)."""
    ys, xs = np.nonzero(mask)
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    centred = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    along = centred @ vt[0]
    pick = int(np.argmax(along)) if rng.random() < 0.5 else int(np.argmin(along))
    return float(points[pick, 0]), float(points[pick, 1])


def _ellipse(cx: float, cy: float, r: float, spec: PairSpec, rng: np.random.Generator,
             points: int = 72) -> list[tuple[float, float]]:
    """Outline of the occluder: a disc, or a randomly turned ellipse of the same area."""
    aspect, turn = 1.0, 0.0
    if spec.occluder_aspect[0] != spec.occluder_aspect[1]:
        aspect = rng.uniform(*spec.occluder_aspect)
        turn = rng.uniform(0, np.pi)
    a, b = r * np.sqrt(aspect), r / np.sqrt(aspect)
    t = np.linspace(0, 2 * np.pi, points, endpoint=False)
    x, y = a * np.cos(t), b * np.sin(t)
    c, s = np.cos(turn), np.sin(turn)
    return [(float(cx + c * u - s * v), float(cy + s * u + c * v)) for u, v in zip(x, y)]


def _polygon(stroke: Stroke, k: int) -> list[tuple[float, float]]:
    return [(float(x) * k, float(y) * k) for x, y in stroke]


def render_pair(strokes: Sequence[Stroke], spec: PairSpec, rng: np.random.Generator) -> Optional[Pair]:
    split = split_body(strokes, spec)
    if split is None:
        return None
    body, marks = split
    placed = _transform(strokes, spec, rng)
    k = spec.supersample
    big = spec.size * k
    level = lambda v: int(round(v * 255))  # noqa: E731

    blob = Image.new("L", (big, big), 0)
    blob_draw = ImageDraw.Draw(blob)
    for i in body:
        blob_draw.polygon(_polygon(placed[i], k), fill=255)
    mask = np.asarray(blob) > 0
    share = float(mask.mean())
    if not (spec.min_body_share <= share <= spec.max_body_share):
        return None

    width = max(1, int(round(rng.uniform(*spec.line_width) * k)))
    ink = Image.new("L", (big, big), 0)
    draw = ImageDraw.Draw(ink)
    for i in marks:
        points = _polygon(placed[i], k)
        if len(points) == 1:
            points = points * 2
        draw.line(points, fill=255, width=width, joint="curve")
        radius = width / 2
        for x, y in (points[0], points[-1]):
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=255)
    inked = np.asarray(ink) > 0
    ink_pixels = int(inked.sum())
    if ink_pixels / (width * big) > spec.max_mark_length:
        return None
    if ink_pixels and float((inked & mask).sum()) / ink_pixels > spec.max_inside_frac:
        return None

    occluder = None
    if rng.random() < spec.occluder_prob:
        cx, cy = _extremity(mask, rng)
        r = rng.uniform(*spec.occluder_radius_frac) * big
        occluder = _ellipse(cx, cy, r, spec, rng)
        ImageDraw.Draw(ink).polygon(occluder, fill=0)
    if spec.blob_blur[1] > 0:
        blob = blob.filter(ImageFilter.GaussianBlur(rng.uniform(*spec.blob_blur) * k))

    condition = Image.new("L", (big, big), level(spec.paper))
    condition.paste(level(spec.shadow_gray), mask=blob)
    if occluder is not None:
        ImageDraw.Draw(condition).polygon(occluder, fill=level(spec.occluder_gray))
    target = condition.copy()
    target.paste(level(spec.ink), mask=ink)

    small = lambda im: np.asarray(im.resize((spec.size, spec.size), Image.LANCZOS))  # noqa: E731
    return Pair(condition=small(condition), target=small(target))
