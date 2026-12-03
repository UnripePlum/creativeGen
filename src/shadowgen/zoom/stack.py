"""A zoom stack: N square images, level i+1 being the centre 1/p of level i seen p times larger.

Consistency (after Generative Powers of Ten, Wang et al. CVPR 2024, re-implemented): a location is
shown by every level that covers it; the stack is made consistent by averaging each level's centre
with the next level shrunk by p (fine -> coarse), then giving every finer level the low frequencies
of its coarser parent while keeping its own detail (coarse -> fine, ``x += up(centre - down(x))``;
``rounds`` repetitions of that correction make it converge, since bilinear ``up`` is not an exact
inverse of average-pool ``down``).
``cyclic`` adds the pair (N-1 -> 0): the last level's centre is the first level shrunk, so a zoom
through all levels ends where it began (an endless loop). That pair joins the averaging only; the
chain 0 -> N-1 stays exact.

Contract
--------
``down(x, p)``: (B, C, H, W) -> (B, C, H/p, W/p) average pool. ``up(x, p)``: nearest upsample.
``centre_box(size, p) -> (lo, hi)``: pixel range of the centre 1/p.
``make_consistent(x, p, cyclic, weight, rounds) -> x'`` on (N, C, H, W); ``weight`` in [0, 1] is
the share of the finer level in each centre average (0.5 = plain mean).
``zoom_frame(stack, s, p, out_px) -> (C, out, out)``: the view at continuous zoom ``s`` in [0, N)
(level floor(s) magnified p ** frac(s)); the finer level is pasted where it covers the view, so
every pixel comes from the sharpest level available. Wraps around when ``s >= N`` (for loops).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def down(x: torch.Tensor, p: int) -> torch.Tensor:
    return F.avg_pool2d(x, p)


def up(x: torch.Tensor, p: int) -> torch.Tensor:
    """Bilinear (a nearest correction would print p x p blocks on the finer level)."""
    return F.interpolate(x, scale_factor=p, mode="bilinear", align_corners=False)


def centre_box(size: int, p: int) -> tuple[int, int]:
    if size % p:
        raise ValueError(f"size {size} not divisible by zoom factor {p}")
    inner = size // p
    lo = (size - inner) // 2
    return lo, lo + inner


def make_consistent(x: torch.Tensor, p: int, cyclic: bool, weight: float = 0.5, rounds: int = 3) -> torch.Tensor:
    n, _, h, _ = x.shape
    lo, hi = centre_box(h, p)
    x = x.clone()
    pairs = [(i, i + 1) for i in range(n - 1)]
    if cyclic:
        # the loop pair first, so its average is carried through the exact chain below
        j = n - 1
        c = x[j:j + 1, :, lo:hi, lo:hi]
        x[j:j + 1, :, lo:hi, lo:hi] = (1 - weight) * c + weight * down(x[0:1], p)
    for i, k in reversed(pairs):                       # fine -> coarse: average the centres
        c = x[i:i + 1, :, lo:hi, lo:hi]
        x[i:i + 1, :, lo:hi, lo:hi] = (1 - weight) * c + weight * down(x[k:k + 1], p)
    for i, k in pairs:                                 # coarse -> fine: finer takes parent's low band
        for _ in range(rounds):
            x[k:k + 1] = x[k:k + 1] + up(x[i:i + 1, :, lo:hi, lo:hi] - down(x[k:k + 1], p), p)
    return x


def zoom_frame(stack: torch.Tensor, s: float, p: int, out_px: int) -> torch.Tensor:
    n, c, h, _ = stack.shape
    s = s % n
    i = int(math.floor(s))
    mag = p ** (s - i)                                  # how much of level i is magnified
    side = h / mag
    grid = _grid(out_px, side / h, stack.device)
    view = F.grid_sample(stack[i:i + 1], grid, mode="bilinear", align_corners=False)[0]
    k = (i + 1) % n
    # the finer level covers the centre 1/p of level i, i.e. a (h/p)/side share of the view
    share = (h / p) / side
    if share < 1:
        g2 = _grid(out_px, 1 / share, stack.device)    # view coords in the finer level's frame
        finer = F.grid_sample(stack[k:k + 1], g2, mode="bilinear", align_corners=False)[0]
        inside = (g2[0].abs() <= 1).all(-1).to(view.dtype)[None]
        view = inside * finer + (1 - inside) * view
    return view.clamp(0, 1)


def _grid(out_px: int, half_extent: float, device) -> torch.Tensor:
    t = (torch.arange(out_px, device=device, dtype=torch.float32) + 0.5) / out_px * 2 - 1
    t = t * half_extent
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    return torch.stack([xx, yy], -1)[None]
