"""Two faces in one black-and-white stripe picture: face A in the widths of vertical stripes, face B in the widths
of horizontal stripes. Shaking the head left-right blurs along x, which averages each vertical stripe into A's
brightness and smears B's horizontal stripes flat; nodding up-down does the reverse. Pure array code, no model.

Contract
--------
``tone(gray, lo_pct, hi_pct, gamma) -> (H, W)`` in [0, 1]: percentile stretch then gamma (a face's own range).
``vertical_stripes(a, period, min_frac, max_frac) -> (H, W) bool``: in each cell of ``period`` columns a white bar
centred in the cell whose width on row y is ``period * (min_frac + (max_frac - min_frac) * mean(a[y, cell]))``.
``horizontal_stripes(b, ...)``: the same along rows (``vertical_stripes`` of the transpose).
``combine(v, h, mode) -> (H, W) float``: "or" (white where either bar is), "xor" or "mean".
``directional_blur(img, axis, length) -> (H, W)``: box blur of ``length`` px along ``axis`` (1 = x, 0 = y);
a stand-in for the eye's motion blur while shaking (axis 1) or nodding (axis 0).
``align(gray, size, top_frac, width_frac, backdrop)``: put the subject (what differs from the plain backdrop)
at a common place and width, backdrop set to one grey, so two faces' outlines coincide.
``separation(pic, a, b, blur) -> dict``: correlations of the shake / nod / still views with A and B and
``sep`` = min(shake_a - shake_b, nod_b - nod_a); higher means each motion shows its own face more.
"""
from __future__ import annotations

import numpy as np


def tone(gray: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0, gamma: float = 1.0) -> np.ndarray:
    lo, hi = np.percentile(gray, [lo_pct, hi_pct])
    x = np.clip((gray - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return x ** gamma


ANCHORS = ("centre", "left", "right")
SAMPLINGS = ("cell", "pixel")


def pixel_stripes(a: np.ndarray, period: int, min_frac: float, max_frac: float, anchor: str = "right") -> np.ndarray:
    """Line halftone: pixel (y, x) is white when its distance from the anchor edge of its cell, as a share of the
    period, is below ``min_frac + (max_frac - min_frac) * a[y, x]``. The moving edge traces the face's own
    contours inside each cell (cell sampling averages them away)."""
    w = a.shape[1]
    u = (np.arange(w) % period) / period
    u = {"left": u, "right": 1.0 - u, "centre": np.abs(2.0 * u - 1.0)}[anchor]
    return u[None, :] < (min_frac + (max_frac - min_frac) * a)


def vertical_stripes(a: np.ndarray, period: int, min_frac: float, max_frac: float,
                     anchor: str = "centre", sampling: str = "cell") -> np.ndarray:
    """``anchor``: "centre" grows the bar both ways; "left"/"right" keeps that edge straight (at the cell's
    centre-line offset by the narrowest width) and moves only the other edge. ``sampling``: "cell" = one width
    per row and cell (row mean), "pixel" = ``pixel_stripes``."""
    if anchor not in ANCHORS:
        raise ValueError(f"unknown anchor {anchor!r}")
    if sampling not in SAMPLINGS:
        raise ValueError(f"unknown sampling {sampling!r}")
    if sampling == "pixel":
        return pixel_stripes(a, period, min_frac, max_frac, anchor)
    h, w = a.shape
    out = np.zeros((h, w), dtype=bool)
    xs = np.arange(w)
    for x0 in range(0, w, period):
        x1 = min(w, x0 + period)
        level = a[:, x0:x1].mean(axis=1)                               # (H,)
        width = period * (min_frac + (max_frac - min_frac) * level)    # (H,)
        centre = (x0 + x1 - 1) / 2.0
        cols = xs[x0:x1][None, :]
        if anchor == "centre":
            out[:, x0:x1] = np.abs(cols - centre) < (width[:, None] / 2.0)
            continue
        edge = centre - period * max_frac / 2.0 if anchor == "left" else centre + period * max_frac / 2.0
        span = (cols - edge) if anchor == "left" else (edge - cols)
        out[:, x0:x1] = (span >= 0) & (span < width[:, None])
    return out


def horizontal_stripes(b: np.ndarray, period: int, min_frac: float, max_frac: float) -> np.ndarray:
    return vertical_stripes(b.T, period, min_frac, max_frac).T


def combine(v: np.ndarray, h: np.ndarray, mode: str) -> np.ndarray:
    if mode == "or":
        return (v | h).astype(np.float32)
    if mode == "xor":
        return (v ^ h).astype(np.float32)
    if mode == "mean":
        return (v.astype(np.float32) + h.astype(np.float32)) / 2.0
    raise ValueError(f"unknown mode {mode!r}")


def directional_blur(img: np.ndarray, axis: int, length: int) -> np.ndarray:
    k = np.ones(max(1, length), dtype=np.float32) / max(1, length)
    pad = [(0, 0), (0, 0)]
    pad[axis] = (length // 2, length - 1 - length // 2)
    p = np.pad(img.astype(np.float32), pad, mode="edge")
    return np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), axis, p)


def subject_box(gray: np.ndarray, threshold: float = 0.08) -> tuple[int, int, int, int]:
    """Bounding box (y0, y1, x0, x1) of what differs from the border's median grey (the plain backdrop)."""
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    ys, xs = np.nonzero(np.abs(gray - np.median(border)) > threshold)
    if len(ys) == 0:
        return 0, gray.shape[0], 0, gray.shape[1]
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def align(gray: np.ndarray, size: int, top_frac: float, width_frac: float, backdrop: float,
          threshold: float = 0.08) -> np.ndarray:
    """Scale and shift so the subject's top sits at ``top_frac`` and its width is ``width_frac`` of the side,
    centred; the plain backdrop becomes ``backdrop``. Returns (size, size) in [0, 1]."""
    from PIL import Image

    y0, y1, x0, x1 = subject_box(gray, threshold)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    flat = np.where(np.abs(gray - np.median(border)) > threshold, gray, backdrop)
    scale = width_frac * size / max(1, x1 - x0)
    im = Image.fromarray((flat * 255).astype(np.uint8))
    im = im.resize((max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale))), Image.LANCZOS)
    canvas = Image.new("L", (size, size), int(backdrop * 255))
    cx = (x0 + x1) / 2 * scale
    canvas.paste(im, (round(size / 2 - cx), round(top_frac * size - y0 * scale)))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def separation(pic: np.ndarray, a: np.ndarray, b: np.ndarray, blur: int) -> dict[str, float]:
    """How much more the shake view (x blur) looks like A than B, and the nod view (y blur) like B than A
    (Pearson correlations on the full-resolution views; stripes left in a view lower its match, as masking does)."""
    def corr(u, v):
        u, v = u.ravel() - u.mean(), v.ravel() - v.mean()
        return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))

    sx, sy = directional_blur(pic, 1, blur), directional_blur(pic, 0, blur)
    r = {"shake_a": corr(sx, a), "shake_b": corr(sx, b), "nod_a": corr(sy, a), "nod_b": corr(sy, b),
         "still_a": corr(pic, a), "still_b": corr(pic, b)}
    r["sep"] = min(r["shake_a"] - r["shake_b"], r["nod_b"] - r["nod_a"])
    return r
