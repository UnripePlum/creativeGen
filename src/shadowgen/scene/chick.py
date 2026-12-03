"""A simple chick drawn on the ellipse of a cast shadow.

Contract
--------
``paint_chick(image, shadow, obj, spec, body_line) -> uint8 image``.
``image`` is H×W×3. ``shadow`` and ``obj`` are H×W bool.
The body is the ellipse of ``shadow``. The head, eye, beak, smile, wing, and
feet are ink. ``body_line`` draws that ellipse; leave it off when the gray
shadow itself is the body. Fractions in ``spec`` are relative to the
ellipse's smaller radius. The input image is not modified.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

_INK = (28, 22, 18)


def paint_chick(
    image: np.ndarray,
    shadow: np.ndarray,
    obj: np.ndarray,
    spec: dict,
    body_line: bool,
) -> np.ndarray:
    """Head on the far side of the shadow, feet under the belly."""
    center, vecs, radii = _fit_ellipse(shadow)
    canvas = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(canvas)
    small = float(min(radii))
    stroke = max(3, int(small / float(spec["stroke_div"])))
    body = _ellipse_points(center, vecs, radii)
    if body_line:
        closed = np.vstack([body, body[:1]])
        draw.line([tuple(p) for p in closed], fill=_INK, width=stroke)

    away = _away(center, obj)
    upper = body[body[:, 1] <= center[1] + small * 0.15]
    front = upper[np.argmax((upper - center) @ away)]
    head_r = small * float(spec["head_frac"])
    head_c = front + away * head_r * float(spec["head_out"]) + np.array([0.0, head_r * float(spec["head_drop"])])
    draw.ellipse(
        [head_c[0] - head_r, head_c[1] - head_r, head_c[0] + head_r, head_c[1] + head_r],
        outline=_INK, width=stroke,
    )
    _eye(draw, head_c, away, head_r, spec)
    _beak(draw, head_c, away, head_r, spec)
    _smile(draw, center, away, small, stroke, spec)
    _wing(draw, center, away, small, stroke, spec)
    _feet(draw, body, away, small, stroke, spec)
    return np.asarray(canvas)


def _fit_ellipse(mask: np.ndarray):
    ys, xs = np.where(mask)
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    center = pts.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov((pts - center).T))
    order = np.argsort(vals)[::-1]
    radii = np.clip(2.0 * np.sqrt(np.clip(vals[order], 1e-6, None)), 8, None)
    return center, vecs[:, order], radii


def _ellipse_points(center, vecs, radii, n=120):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circle = np.stack([np.cos(t) * radii[0], np.sin(t) * radii[1]], axis=1)
    return center + circle @ vecs.T


def _away(center: np.ndarray, obj: np.ndarray) -> np.ndarray:
    if obj.any():
        ys, xs = np.where(obj)
        away = center - np.array([xs.mean(), ys.mean()])
    else:
        away = np.array([1.0, 0.0])
    away = np.array([away[0], 0.0])
    norm = float(np.linalg.norm(away))
    if norm < 1:
        return np.array([1.0, 0.0])
    return away / norm


def _eye(draw, head_c, away, head_r, spec) -> None:
    eye_c = head_c + away * head_r * float(spec["eye_along"]) + np.array([0.0, -head_r * float(spec["eye_up"])])
    eye_r = max(4, int(head_r * float(spec["eye_frac"])))
    draw.ellipse([eye_c[0] - eye_r, eye_c[1] - eye_r, eye_c[0] + eye_r, eye_c[1] + eye_r], fill=_INK)


def _beak(draw, head_c, away, head_r, spec) -> None:
    base = head_c + away * head_r * float(spec["beak_along"]) + np.array([0.0, head_r * float(spec["beak_drop"])])
    tip = base + away * head_r * float(spec["beak_frac"])
    side = np.array([-away[1], away[0]])
    half = head_r * float(spec["beak_half"])
    draw.polygon([tuple(base + side * half), tuple(tip), tuple(base - side * half * 0.45)], fill=_INK)


def _smile(draw, center, away, small, stroke, spec) -> None:
    smile = center + away * small * float(spec["smile_along"]) + np.array([0.0, small * float(spec["smile_drop"])])
    sw, sh = small * float(spec["smile_w"]), small * float(spec["smile_h"])
    draw.arc([smile[0] - sw, smile[1] - sh, smile[0] + sw, smile[1] + sh], 20, 160, fill=_INK, width=stroke)


def _wing(draw, center, away, small, stroke, spec) -> None:
    back = center - away * small * float(spec["wing_back"])
    wr = small * float(spec["wing_r"])
    draw.arc(
        [back[0] - wr * 0.85, back[1] - wr * 0.55, back[0] + wr * 0.15, back[1] + wr * 0.7],
        250, 70, fill=_INK, width=stroke,
    )


def _feet(draw, body, away, small, stroke, spec) -> None:
    bottom = body[np.argmax(body[:, 1])]
    drop = small * float(spec["foot_frac"])
    spread = small * float(spec["foot_spread"])
    forward = 1.0 if away[0] >= 0 else -1.0
    toe = drop * float(spec["toe_frac"])
    for sign in (-1.0, 1.0):
        hx = float(bottom[0] + sign * spread)
        hy = float(bottom[1] - stroke)
        foot = hy + drop
        draw.line([(hx, hy), (hx, foot)], fill=_INK, width=stroke)
        draw.line([(hx - forward * toe * 0.75, foot + toe * 0.12), (hx, foot)], fill=_INK, width=stroke)
        draw.line([(hx, foot), (hx + forward * toe * 0.12, foot + toe * 0.8)], fill=_INK, width=stroke)
        draw.line([(hx, foot), (hx + forward * toe * 0.95, foot + toe * 0.05)], fill=_INK, width=stroke)
