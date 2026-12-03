"""Directional hybrid picture, solved in closed form in the Fourier domain (no model, no learning).

Why: shaking the head blurs the view along x, nodding along y, and the eye also blurs a little in every direction.
A shake view therefore keeps only content with low x-frequency, a nod view only content with low y-frequency.
So face A can live in horizontal structures (eyes, brows, mouth, which are horizontal edges) and face B in vertical
structures, and the coarse blobs both views share are a compromise. Instead of hand-made stripe widths we pick the
picture p that makes both simulated views match their faces as closely as possible, per frequency.

Contract
--------
``views(p, length, sigma) -> (shake, nod, still)``: what the eye sees: box blur of ``length`` px along x (shake) or
y (nod), then a Gaussian of ``sigma`` px (the eye's own blur); ``still`` is the Gaussian only.
``solve(a, b, length, sigma, still_weight, still_target) -> (H, W) float``: least squares, per frequency,
  min |G Hx P - G A|^2 + |G Hy P - G B|^2 + still_weight |G P - G M|^2, with M a flat ``still_target`` grey;
  the result is stretched into [0, 1] (a linear map, so view-to-face correlations are unchanged).
``line_screen(p, period) -> (H, W) float``: white diagonal lines on black whose width follows p, a binary
picture whose screen period is fine enough for the eye's blur to remove.
``score(p, a, b, length, sigma) -> dict``: correlations of the three views with the eye-blurred faces, and
``sep`` = min(shake_a - shake_b, nod_b - nod_a) as in ``encode.separation``.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-4          # keeps frequencies no view can see from blowing up
STRETCH_PCT = (1.0, 99.0)


def _freqs(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    return np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :]


def _gauss_ft(shape, sigma: float) -> np.ndarray:
    fy, fx = _freqs(shape)
    return np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))


def _box_ft(shape, length: int, axis: int) -> np.ndarray:
    k = np.zeros(shape)
    idx = (np.arange(length) - length // 2) % shape[axis]
    if axis == 1:
        k[0, idx] = 1.0 / length
    else:
        k[idx, 0] = 1.0 / length
    return np.fft.fft2(k)


def _pad(img: np.ndarray, pad: int) -> np.ndarray:
    return np.pad(img.astype(np.float64), pad, mode="edge")


def _filter(img: np.ndarray, ft: np.ndarray) -> np.ndarray:
    return np.fft.ifft2(np.fft.fft2(img) * ft).real


def views(p: np.ndarray, length: int, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pad = length + int(4 * sigma)
    q = _pad(p, pad)
    g = _gauss_ft(q.shape, sigma)
    out = [_filter(q, g * _box_ft(q.shape, length, 1)), _filter(q, g * _box_ft(q.shape, length, 0)), _filter(q, g)]
    return tuple(v[pad:-pad, pad:-pad] for v in out)


def solve(a: np.ndarray, b: np.ndarray, length: int, sigma: float, still_weight: float = 0.0,
          still_target: float = 0.5) -> np.ndarray:
    pad = length + int(4 * sigma)
    A, B = np.fft.fft2(_pad(a, pad)), np.fft.fft2(_pad(b, pad))
    shape = A.shape
    g = _gauss_ft(shape, sigma)
    gx, gy = g * _box_ft(shape, length, 1), g * _box_ft(shape, length, 0)
    M = np.fft.fft2(np.full(shape, still_target))
    num = np.conj(gx) * g * A + np.conj(gy) * g * B + still_weight * g * g * M
    den = np.abs(gx) ** 2 + np.abs(gy) ** 2 + still_weight * g * g + EPS
    p = np.fft.ifft2(num / den).real[pad:-pad, pad:-pad]
    lo, hi = np.percentile(p, STRETCH_PCT)
    return np.clip((p - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def line_screen(p: np.ndarray, period: int) -> np.ndarray:
    h, w = p.shape
    y, x = np.mgrid[0:h, 0:w]
    ramp = np.abs(((x + y) % period) / period * 2.0 - 1.0)     # 0 at line centre, 1 between lines
    return (ramp < p).astype(np.float32)


def score(p: np.ndarray, a: np.ndarray, b: np.ndarray, length: int, sigma: float) -> dict[str, float]:
    def corr(u, v):
        u, v = u.ravel() - u.mean(), v.ravel() - v.mean()
        return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))

    shake, nod, still = views(p, length, sigma)
    ga, gb = views(a, 1, sigma)[2], views(b, 1, sigma)[2]
    r = {"shake_a": corr(shake, ga), "shake_b": corr(shake, gb), "nod_a": corr(nod, ga), "nod_b": corr(nod, gb),
         "still_a": corr(still, ga), "still_b": corr(still, gb)}
    r["sep"] = min(r["shake_a"] - r["shake_b"], r["nod_b"] - r["nod_a"])
    return r
