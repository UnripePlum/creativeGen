"""Concealment: how much the shadow is needed to read the subject (after ShadowDraw, arXiv
2512.05110: CLIP(full) - CLIP(shadow contour erased)).

Contract
--------
``concealment(scorer, lines, contour, composite, texts, stroke_rgb) -> Concealment``:
  - ``drawing``: CLIP(lines with the shadow contour stroke inked) - CLIP(lines);
  - ``composite``: CLIP(composite with gray shadow and footprint) - CLIP(lines);
plus the three raw scores. Positive means the shadow helps CLIP see the subject.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol, Sequence

import torch

from shadowgen.drawing.compose import overlay_stroke


class Scorer(Protocol):
    def score(self, images: Sequence[torch.Tensor], texts: Sequence[str]) -> torch.Tensor: ...


@dataclass(frozen=True)
class Concealment:
    clip_lines: float
    clip_lines_contour: float
    clip_composite: float
    drawing: float
    composite: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def concealment(
    scorer: Scorer,
    lines: torch.Tensor,
    contour: torch.Tensor,
    composite: torch.Tensor,
    texts: Sequence[str],
    stroke_rgb: Sequence[float],
) -> Concealment:
    with_contour = overlay_stroke(lines, contour, stroke_rgb)
    s_lines, s_contour, s_comp = (float(v) for v in scorer.score([lines, with_contour, composite], texts))
    return Concealment(
        clip_lines=s_lines, clip_lines_contour=s_contour, clip_composite=s_comp,
        drawing=s_contour - s_lines, composite=s_comp - s_lines,
    )
