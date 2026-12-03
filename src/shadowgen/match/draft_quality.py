"""Automatic quality numbers for a draft (used to choose the draft template, never by eye).

Contract
--------
``draft_quality(image, parse_spec, spec) -> DraftQuality``:
  passed       = the parser accepts the draft (one subject, no ink at the border);
  whiteness    = share of non-ink pixels whose paper-normalised luminance >= ``whiteness_level``;
  ink_coverage = ink share of the canvas (parse resolution); ``in_band`` if within ``ink_band``;
  interior_ink = ink share of the main silhouette eroded by ``interior_erode_frac`` x sqrt(area)
                 (ink away from the outline: patterns, clothes, shading; low is good);
  closes       = the fill of the ink bridged by 1 px holds >= ``closes_min_ratio`` of the silhouette.
interior_ink and closes are None when the draft did not pass.
``rank_templates(rows) -> list[dict]``: per template the pass rate and means, sorted by pass rate
(high first), then interior ink (low first).
"""
from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import torch

from shadowgen.drawing.components import dilate, erode, fill_holes
from shadowgen.match.parse import ParseSpec, main_component, normalised_luminance, parse_draft


@dataclass(frozen=True)
class QualitySpec:
    paper_quantile: float
    whiteness_level: float
    ink_band: tuple[float, float]
    interior_erode_frac: float
    closes_min_ratio: float


@dataclass(frozen=True)
class DraftQuality:
    passed: bool
    rejected: Optional[str]
    whiteness: float
    ink_coverage: float
    in_band: bool
    interior_ink: Optional[float]
    closes: Optional[bool]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def draft_quality(image: torch.Tensor, parse_spec: ParseSpec, spec: QualitySpec) -> DraftQuality:
    p = parse_draft(image, parse_spec)
    lum = normalised_luminance(image, spec.paper_quantile)
    paper = lum >= parse_spec.ink_threshold
    whiteness = float(((lum >= spec.whiteness_level) & paper).sum() / paper.sum().clamp_min(1))
    cov = float(p.ink.float().mean())
    in_band = spec.ink_band[0] <= cov <= spec.ink_band[1]
    if p.rejected:
        return DraftQuality(False, p.rejected, whiteness, cov, in_band, None, None)
    sil = main_component(p.silhouette)
    area = float(sil.sum())
    core = erode(sil, spec.interior_erode_frac * area ** 0.5)
    interior = float((p.ink & core).sum() / core.sum().clamp_min(1))
    closes = float((fill_holes(dilate(p.ink, 1.0)) & sil).sum()) / max(area, 1.0) >= spec.closes_min_ratio
    return DraftQuality(True, None, whiteness, cov, in_band, interior, closes)


def rank_templates(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for t in sorted({r["template"] for r in rows}):
        rs = [r for r in rows if r["template"] == t]
        ok = [r for r in rs if r["passed"]]
        out.append({
            "template": t, "n": len(rs), "pass_rate": len(ok) / len(rs),
            "whiteness": statistics.fmean(r["whiteness"] for r in rs),
            "ink_coverage": statistics.fmean(r["ink_coverage"] for r in rs),
            "in_band_rate": sum(r["in_band"] for r in rs) / len(rs),
            "interior_ink": statistics.fmean(r["interior_ink"] for r in ok) if ok else float("inf"),
            "closes_rate": sum(bool(r["closes"]) for r in ok) / len(ok) if ok else 0.0,
        })
    return sorted(out, key=lambda e: (-e["pass_rate"], e["interior_ink"]))
