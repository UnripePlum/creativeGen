"""Score a fitted region against a family entry. Every term is kept in the output.

Contract
--------
``score_match(fit, region_share, features, outside, footprint, visible, spec) -> MatchScore``.
``features`` / ``outside`` are the region's ink classes in draft space (any resolution);
``footprint`` / ``visible`` (= shadow minus footprint) are float masks (M, M) of the entry.
  cover  = share of (features | outside) ink that the footprint would hide;
  tail   = distance from the footprint centroid to the centroid of the inside features, divided by
           the farthest visible-shadow pixel's distance (0..1; 0 when there are no features):
           high when the face sits at the far end and the object at the tail;
  share  = region area / silhouette area;
  score  = iou - w_cover * cover + w_tail * tail + w_share * share.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from shadowgen.match.fit import Fit, _params, warp


@dataclass(frozen=True)
class ScoreSpec:
    w_cover: float
    w_tail: float
    w_share: float


@dataclass(frozen=True)
class MatchScore:
    iou: float
    cover: float
    tail: float
    share: float
    score: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _centroid(m: torch.Tensor) -> torch.Tensor:
    n = m.shape[-1]
    c = (torch.arange(n, dtype=torch.float32) + 0.5) / n * 2 - 1
    w = m.sum().clamp_min(1e-8)
    return torch.stack([(m * c[None, :]).sum() / w, (m * c[:, None]).sum() / w])


def score_match(
    fit: Fit, region_share: float, features: torch.Tensor, outside: torch.Tensor,
    footprint: torch.Tensor, visible: torch.Tensor, spec: ScoreSpec,
) -> MatchScore:
    m = footprint.shape[-1]
    p = _params([fit.transform])
    feat = warp(features, p, m)[0]
    ink = torch.maximum(feat, warp(outside, p, m)[0])
    cover = float((ink * footprint).sum() / ink.sum().clamp_min(1e-8))
    tail = 0.0
    if float(feat.sum()) > 0 and float(footprint.sum()) > 0:
        cf = _centroid(footprint)
        c = (torch.arange(m, dtype=torch.float32) + 0.5) / m * 2 - 1
        d = ((c[None, :] - cf[0]) ** 2 + (c[:, None] - cf[1]) ** 2).sqrt()
        far = float((d * (visible > 0.5)).max()) or 1.0
        tail = min(float((_centroid(feat) - cf).norm()) / far, 1.0)
    score = fit.iou - spec.w_cover * cover + spec.w_tail * tail + spec.w_share * region_share
    return MatchScore(fit.iou, cover, tail, region_share, score)
