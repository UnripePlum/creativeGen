"""Parse a free line-drawing draft into candidate shadow regions.

Contract
--------
``parse_draft(image (3, H, W) in [0, 1], spec) -> ParsedDraft`` at ``spec.parse_px``:
  ink         = luminance < ink_threshold (area-downsampled: a cell is ink if its ink share >= ink_share);
                with ``paper_quantile`` set, the luminance is first divided by that quantile of the
                image's luminance (the paper tone), so a tinted background still reads as paper
  rejected    = "border" if ink lies within ``border_band_px`` of the edge; "several" if the drawing's
                silhouette has more than one component holding >= ``animal_min_share`` of it;
                "empty" if there is no silhouette; else None.
  silhouette  = everything not connected to the border through non-ink pixels once the ink is
                thickened by the largest gap radius of ``closing_radii``, eroded back by that radius.
  regions     = "opened": for each f in ``opening_fracs``, the largest component of the main
                silhouette component opened with a disk of radius f x sqrt(area) (head and body stay,
                legs, tails, fins and ears drop); then, if ``include_enclosed``, for each gap radius r: the components of non-ink pixels after thickening the ink by r
                (this bridges outline gaps narrower than about 2r; a plain morphological closing does
                not bridge gaps in thin lines) that do not touch the border, holes filled (eyes belong
                to the region), grown back by r + ``region_grow_px``; kept if their
                area >= ``min_region_share`` of the silhouette; near-duplicates (IoU >=
                ``dedupe_iou``) dropped; plus the whole silhouette.
``ink_classes(ink, region, band_px) -> InkClasses``: boundary strokes (ink within ``band_px`` of
the region edge), features (ink inside the region, not boundary), outside (the rest).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from shadowgen.drawing.components import (
    component_areas, dilate, erode, fill_holes, label_components, touches_border,
)
from shadowgen.drawing.ink import luminance


@dataclass(frozen=True)
class ParseSpec:
    parse_px: int
    ink_threshold: float
    ink_share: float
    border_band_px: int
    closing_radii: tuple[float, ...]
    region_grow_px: float
    min_region_share: float
    animal_min_share: float
    dedupe_iou: float
    paper_quantile: Optional[float] = None       # None: no paper-tone normalisation (round 3)
    opening_fracs: tuple[float, ...] = ()         # () : no opened-silhouette regions (round 3)
    include_enclosed: bool = True


@dataclass(frozen=True)
class Region:
    mask: torch.Tensor     # bool (P, P)
    kind: str              # "opened" | "enclosed" | "silhouette"
    param: float           # gap radius (enclosed, silhouette) or opening fraction (opened)
    share: float           # area / silhouette area


@dataclass(frozen=True)
class ParsedDraft:
    ink: torch.Tensor          # bool (P, P)
    silhouette: torch.Tensor   # bool (P, P)
    regions: tuple[Region, ...]
    rejected: Optional[str]


@dataclass(frozen=True)
class InkClasses:
    boundary: torch.Tensor
    features: torch.Tensor
    outside: torch.Tensor


def normalised_luminance(image: torch.Tensor, paper_quantile: Optional[float]) -> torch.Tensor:
    lum = luminance(image)
    if paper_quantile is None:
        return lum
    paper = torch.quantile(lum.flatten()[:: max(1, lum.numel() // 200_000)], paper_quantile).clamp_min(1e-3)
    return (lum / paper).clamp(0, 1)


def ink_mask(image: torch.Tensor, threshold: float, size: int, share: float,
             paper_quantile: Optional[float] = None) -> torch.Tensor:
    ink = (normalised_luminance(image, paper_quantile) < threshold).float()
    if ink.shape[-1] != size:
        ink = F.adaptive_avg_pool2d(ink[None], size)[0]
    return ink[0] >= share


def ink_classes(ink: torch.Tensor, region: torch.Tensor, band_px: float) -> InkClasses:
    band = dilate(region, band_px) & ~erode(region, band_px)
    boundary = ink & band
    return InkClasses(boundary=boundary, features=ink & region & ~band, outside=ink & ~region & ~band)


def _iou(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def _enclosed(ink: torch.Tensor, r: float) -> list[torch.Tensor]:
    labels, n = label_components(~dilate(ink, r))
    border = touches_border(labels, n)
    return [labels == k for k in range(1, n + 1) if not border[k]]


def main_component(mask: torch.Tensor) -> torch.Tensor:
    labels, n = label_components(mask)
    if n == 0:
        return mask
    areas = component_areas(labels, n)
    areas[0] = -1
    return labels == int(torch.argmax(areas))


def opened_body(sil: torch.Tensor, frac: float) -> torch.Tensor:
    r = frac * float(sil.sum()) ** 0.5
    return main_component(dilate(erode(sil, r), r) & sil)


def parse_draft(image: torch.Tensor, spec: ParseSpec) -> ParsedDraft:
    ink = ink_mask(image, spec.ink_threshold, spec.parse_px, spec.ink_share, spec.paper_quantile)
    b = spec.border_band_px
    empty = torch.zeros_like(ink)
    if ink[:b].any() or ink[-b:].any() or ink[:, :b].any() or ink[:, -b:].any():
        return ParsedDraft(ink, empty, (), "border")
    r_max = max(spec.closing_radii)
    sil = erode(fill_holes(dilate(ink, r_max)), r_max) | ink
    area = float(sil.sum())
    if area == 0:
        return ParsedDraft(ink, sil, (), "empty")
    labels, n = label_components(sil)
    big = (component_areas(labels, n)[1:].float() >= spec.animal_min_share * area).sum()
    if int(big) > 1:
        return ParsedDraft(ink, sil, (), "several")

    regions: list[Region] = []
    main = main_component(sil)
    for f in spec.opening_fracs:
        m = opened_body(main, f)
        share = float(m.sum()) / area
        if share >= spec.min_region_share and not any(_iou(m, q.mask) >= spec.dedupe_iou for q in regions):
            regions.append(Region(m, "opened", float(f), share))
    for r in (spec.closing_radii if spec.include_enclosed else ()):
        for comp in _enclosed(ink, r):
            m = dilate(fill_holes(comp), r + spec.region_grow_px) & sil
            share = float(m.sum()) / area
            if share < spec.min_region_share:
                continue
            if any(_iou(m, q.mask) >= spec.dedupe_iou for q in regions):
                continue
            regions.append(Region(m, "enclosed", float(r), share))
    regions.append(Region(sil, "silhouette", float(max(spec.closing_radii)), 1.0))
    return ParsedDraft(ink, sil, tuple(regions), None)
