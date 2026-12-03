"""Binary-mask primitives without SciPy: connected components (8-connectivity), morphology,
hole filling, border tests. Masks are bool tensors (H, W) on CPU.

Contract
--------
``label_components(mask) -> (labels int64 (H, W), n)``: 0 = background, components 1..n
(ordered by their smallest flat pixel index). Max-label propagation over 3x3 neighbourhoods with
pointer jumping, so long thin strokes converge in a few dozen iterations.
``component_areas(labels, n)``, ``touches_border(labels, n, band)`` -> per-component tensors
(index 0 unused).
``dilate(mask, r)``, ``erode(mask, r)``, ``close(mask, r)`` with a disk of radius r pixels;
``fill_holes(mask)``: adds every non-mask component that does not touch the border.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from shadowgen.scene.shadow import disk_kernel


_NEIGHBOURS = ((0, 1), (1, -1), (1, 0), (1, 1))  # half of the 8-neighbourhood (edges are symmetric)


def label_components(mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Union-find by hooking + shortcutting over the pixel-adjacency edges (8-connectivity)."""
    m = mask.cpu().numpy().astype(bool)
    h, w = m.shape
    ids = np.full((h, w), -1, dtype=np.int64)
    n_fg = int(m.sum())
    ids[m] = np.arange(n_fg)
    us, vs = [], []
    for dy, dx in _NEIGHBOURS:
        x0, x1 = max(0, -dx), w - max(0, dx)
        a = ids[0: h - dy, x0:x1]
        b = ids[dy:h, x0 + dx: x1 + dx]
        ok = (a >= 0) & (b >= 0)
        us.append(a[ok])
        vs.append(b[ok])
    u, v = np.concatenate(us), np.concatenate(vs)
    parent = np.arange(n_fg)
    while True:
        pu, pv = parent[u], parent[v]
        lo, hi = np.minimum(pu, pv), np.maximum(pu, pv)
        diff = lo != hi
        if not diff.any():
            break
        np.minimum.at(parent, hi[diff], lo[diff])   # hook the larger root under the smaller
        while True:                                  # shortcut until every node points at a root
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
    out = np.zeros((h, w), dtype=np.int64)
    if n_fg == 0:
        return torch.from_numpy(out), 0
    roots, inverse = np.unique(parent, return_inverse=True)  # roots are minimal ids = first pixels
    out[m] = inverse + 1
    return torch.from_numpy(out), int(roots.size)


def component_areas(labels: torch.Tensor, n: int) -> torch.Tensor:
    return torch.bincount(labels.reshape(-1), minlength=n + 1)


def touches_border(labels: torch.Tensor, n: int, band: int = 1) -> torch.Tensor:
    edge = torch.zeros_like(labels, dtype=torch.bool)
    edge[:band], edge[-band:], edge[:, :band], edge[:, -band:] = True, True, True, True
    hit = torch.zeros(n + 1, dtype=torch.bool)
    hit[labels[edge].unique()] = True
    hit[0] = False
    return hit


def dilate(mask: torch.Tensor, r: float) -> torch.Tensor:
    if r <= 0:
        return mask.clone()
    k = disk_kernel(r)
    return F.conv2d(mask[None, None].float(), k, padding=k.shape[-1] // 2)[0, 0] > 0


def erode(mask: torch.Tensor, r: float) -> torch.Tensor:
    return ~dilate(~mask, r)


def close(mask: torch.Tensor, r: float) -> torch.Tensor:
    return erode(dilate(mask, r), r)


def fill_holes(mask: torch.Tensor) -> torch.Tensor:
    labels, n = label_components(~mask)
    border = touches_border(labels, n)
    holes = (labels > 0) & ~border[labels]
    return mask | holes
