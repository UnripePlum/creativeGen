"""Box-counting fractal dimension of a binarised shadow's contour.

ShadowDraw (arXiv 2512.05110) scores shadow informativeness by the fractal dimension of the
shadow contour via multi-scale box counting (Falconer, Fractal Geometry, 2013).

Contract
--------
``contour(mask)`` returns the boundary pixels of a (H, W) bool mask (mask minus its 4-neighbour
erosion). ``box_counting_dimension(points, box_sizes)`` fits log N(s) = -D log s + c by least
squares, where N(s) counts s x s boxes containing at least one set pixel; NaN if the set is empty.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def contour(mask: torch.Tensor) -> torch.Tensor:
    m = F.pad(mask.float()[None, None], (1, 1, 1, 1))
    neighbours = torch.minimum(torch.minimum(m[..., 1:-1, :-2], m[..., 1:-1, 2:]),
                               torch.minimum(m[..., :-2, 1:-1], m[..., 2:, 1:-1]))
    return mask & ~(neighbours[0, 0] > 0.5)


def box_counting_dimension(points: torch.Tensor, box_sizes: Sequence[int]) -> float:
    if not bool(points.any()):
        return float("nan")
    p = points.float()[None, None]
    log_s, log_n = [], []
    for s in box_sizes:
        n = int((F.max_pool2d(p, int(s), stride=int(s), ceil_mode=True) > 0).sum())
        log_s.append(math.log(s))
        log_n.append(math.log(n))
    xs, ys = torch.tensor(log_s, dtype=torch.float64), torch.tensor(log_n, dtype=torch.float64)
    xc = xs - xs.mean()
    slope = float((xc * (ys - ys.mean())).sum() / (xc * xc).sum())
    return -slope
