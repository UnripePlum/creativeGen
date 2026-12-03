"""Place a line drawing on a fixed corner scene so the shadow covers the body.

The object and its cast shadow stay as rendered. Only the drawing moves (a similarity:
rotation, scale, translation, optional mirror). Ink on the shadow is dropped except small
interior marks such as eyes. Ink on the paper, outside the body, stays (legs, tail, beak).

Contract
--------
``square_content(image, edge_frac, ink_threshold, pad_frac, frame_frac) -> (3, S, S)``
crops to the dark strokes, ignoring a frame of ``edge_frac``, pads onto a white square, then
whitens a ``frame_frac`` border so a photographed page edge is not read as ink.
``kept_ink(ink, region, shadow, obj, band_px, max_feature_frac) -> bool (H, W)`` keeps
interior marks smaller than ``max_feature_frac`` of the region, and outside strokes that are
not on the shadow or the object. The body outline (ink near the region edge, and any stroke
lying on the shadow) is dropped.
``paper_composite(object_rgba, shadow, ...) -> (background, visible, footprint)`` builds the
corner photo the drawing is placed on.
``place_drawing(drawing, background, visible, footprint, spec, generator) -> Placement``.
``visible`` and ``footprint`` are (H, W) in [0, 1]; ``background`` is (3, H, W). A rejected
parse leaves the background unchanged and white lines. When ``spec.strokes`` is set, a stroke
that turns away from the shadow (a ground line at the end of a leg) is removed
(``drawing.strokes.erase_ground``), and a crossed scribble outside the shadow is
replaced by a few strokes that leave it (``drawing.strokes.untangle``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from shadowgen.drawing.components import component_areas, label_components
from shadowgen.drawing.ink import luminance
from shadowgen.drawing.strokes import StrokeSpec, erase_ground, untangle
from shadowgen.match.fit import FitSpec, _params, fit, warp, warp_image
from shadowgen.match.parse import ParseSpec, ink_classes, normalised_luminance, parse_draft
from shadowgen.match.score import ScoreSpec, score_match


@dataclass(frozen=True)
class PlaceSpec:
    parse: ParseSpec
    fit: FitSpec
    score: ScoreSpec
    match_px: int
    body_share: float
    paper_quantile: Optional[float]
    ink_threshold: float
    boundary_band_px: float
    max_feature_frac: float
    min_ink_area_px: int
    crop_edge_frac: float
    crop_ink_threshold: float
    crop_pad_frac: float
    crop_frame_frac: float
    strokes: Optional[StrokeSpec] = None


@dataclass(frozen=True)
class Placement:
    composite: torch.Tensor
    lines: torch.Tensor
    iou: float
    score: float
    rejected: Optional[str]


def paper_composite(
    object_rgba: torch.Tensor, shadow: torch.Tensor, shadow_gray: float, shadow_threshold: float,
    alpha_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``object_rgba`` (H, W, 4) and ``shadow`` (H, W), both in [0, 1].

    Returns the corner photo (3, H, W), the visible shadow bool mask, and the object bool mask.
    """
    alpha = object_rgba[..., 3]
    visible = (shadow > shadow_threshold) & (alpha < alpha_threshold)
    paper = torch.ones(3, shadow.shape[0], shadow.shape[1], dtype=object_rgba.dtype)
    gray = paper * shadow_gray
    below = torch.where(visible[None], gray, paper)
    rgb = object_rgba[..., :3].permute(2, 0, 1)
    background = rgb * alpha[None] + below * (1 - alpha[None])
    return background, visible, alpha >= alpha_threshold


def square_content(
    image: torch.Tensor, edge_frac: float, ink_threshold: float, pad_frac: float, frame_frac: float,
) -> torch.Tensor:
    lum = luminance(image)[0]
    h, w = lum.shape
    margin = int(edge_frac * min(h, w))
    ink = lum < ink_threshold
    if margin > 0:
        ink = ink.clone()
        ink[:margin] = False
        ink[-margin:] = False
        ink[:, :margin] = False
        ink[:, -margin:] = False
    ys, xs = torch.where(ink)
    if ys.numel() == 0:
        side = max(h, w)
        canvas = torch.ones(3, side, side, dtype=image.dtype)
        canvas[:, :h, :w] = image
        return canvas
    pad = int(pad_frac * min(h, w))
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    crop = image[:, y0:y1, x0:x1]
    side = max(crop.shape[-2], crop.shape[-1])
    canvas = torch.ones(3, side, side, dtype=image.dtype)
    oy = (side - crop.shape[-2]) // 2
    ox = (side - crop.shape[-1]) // 2
    canvas[:, oy:oy + crop.shape[-2], ox:ox + crop.shape[-1]] = crop
    frame = int(frame_frac * side)
    if frame > 0:
        canvas[:, :frame] = 1
        canvas[:, -frame:] = 1
        canvas[:, :, :frame] = 1
        canvas[:, :, -frame:] = 1
    return canvas


def kept_ink(
    ink: torch.Tensor, region: torch.Tensor, shadow: torch.Tensor, obj: torch.Tensor,
    band_px: float, max_feature_frac: float,
) -> torch.Tensor:
    classes = ink_classes(ink.bool(), region.bool(), band_px)
    feat = classes.features
    labels, n = label_components(feat)
    if n:
        cap = max(1.0, max_feature_frac * float(region.bool().sum()))
        small = component_areas(labels, n) <= cap
        small[0] = False
        feat = small[labels]
    on_scene = ~shadow.bool() & ~obj.bool()
    return (feat | (classes.outside & on_scene)) & ~obj.bool()


def _blank(background: torch.Tensor, reason: str) -> Placement:
    white = torch.ones_like(background)
    return Placement(background, white, 0.0, 0.0, reason)


def place_drawing(
    drawing: torch.Tensor, background: torch.Tensor, visible: torch.Tensor, footprint: torch.Tensor,
    spec: PlaceSpec, generator: torch.Generator,
) -> Placement:
    canvas = square_content(
        drawing, spec.crop_edge_frac, spec.crop_ink_threshold, spec.crop_pad_frac, spec.crop_frame_frac,
    )
    parsed = parse_draft(canvas, spec.parse)
    opened = [r for r in parsed.regions if r.kind == "opened"]
    if parsed.rejected is not None or not opened:
        return _blank(background, parsed.rejected or "no-body")
    region = min(opened, key=lambda r: abs(r.share - spec.body_share))
    target = F.adaptive_avg_pool2d(visible.float()[None, None], spec.match_px)[0, 0]
    obj = F.adaptive_avg_pool2d(footprint.float()[None, None], spec.match_px)[0, 0]
    fits = fit(region.mask.float(), target[None], spec.fit, generator)
    if not fits:
        return _blank(background, "no-fit")
    draft = ink_classes(parsed.ink, region.mask, max(spec.boundary_band_px * spec.match_px / background.shape[-1], 1.0))
    scored = [
        (score_match(f, region.share, draft.features.float(), draft.outside.float(), obj, target, spec.score), f)
        for f in fits
    ]
    best, chosen = max(scored, key=lambda pair: pair[0].score)
    height = background.shape[-1]
    cover = warp(torch.ones(canvas.shape[-2], canvas.shape[-1]), _params([chosen.transform]), height)[0]
    placed = warp_image(canvas, chosen.transform, height)
    placed = torch.where(cover > 0.5, placed, torch.ones_like(placed)).clamp(0, 1)
    ink = normalised_luminance(placed, spec.paper_quantile)[0] < spec.ink_threshold
    labels, n = label_components(ink)
    if n and spec.min_ink_area_px > 0:
        big = component_areas(labels, n) >= spec.min_ink_area_px
        big[0] = False
        ink = big[labels]
    reg = warp(region.mask.float(), _params([chosen.transform]), height)[0] > 0.5
    keep = kept_ink(ink, reg, visible > 0.5, footprint > 0.5, spec.boundary_band_px, spec.max_feature_frac)
    if spec.strokes is not None:
        body = (visible > 0.5) | (footprint > 0.5)
        keep = erase_ground(keep, body, spec.strokes)
        keep = untangle(keep, body, spec.strokes)
    k = keep.float()[None]
    lines = torch.ones_like(background) * (1 - k)
    return Placement(background * (1 - k), lines, best.iou, best.score, None)
