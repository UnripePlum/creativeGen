"""Assemble a matched draft into the final picture (automatic pipeline code).

The drawing stays upright and at its own resolution; the family's shadow, footprint and object
colour are warped into the draft frame (rotating the whole scene is free in a top-down view).

Contract
--------
``assemble_match(draft (3, H, W), region (P, P) bool, transform, shadow, footprint, object_rgb,
crisp, spec) -> MatchPicture``; family arrays are float in [0, 1]: (Hf, Hf), (Hf, Hf), (3, Hf, Hf)
(object_rgb premultiplied by the footprint). Steps:
  1. mirror the draft if the transform says so; crisp ink (``drawing.crisp_ink``);
  2. paper ink = ink minus the erased part minus ink under the footprint (grown by
     ``footprint_guard_px``). ``erase="outline"``: only the region's boundary strokes (within
     ``boundary_band_px``) are erased. ``erase="body"``: every stroke inside the region grown by
     ``boundary_band_px`` is erased (outline, fill, pattern), except small marks that lie wholly
     inside the region shrunk by the band (eyes, mouth: at most ``feature_max_frac`` of the region
     each), so the lines alone miss the body and the shadow has to supply it (``erase_body``);
  3. composite = paper x (1 - (1 - shadow_gray) x visible shadow), black ink on top, then the
     object: its own colour when ``object_rgb`` is non-zero, else the flat stand-in;
     lines = black ink on white;
  4. frame: square crop around ink | shadow | footprint with ``margin_frac`` margin, resized to
     ``out_px``; overlay = composite with the region outline and the visible-shadow outline;
     the shadow and footprint masks are returned in the same frame (for Arm H resampling).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from shadowgen.drawing.components import component_areas, dilate, erode, label_components
from shadowgen.drawing.crisp_ink import CrispInkSpec, crisp_ink
from shadowgen.match.fit import Transform, _rot


@dataclass(frozen=True)
class AssembleSpec:
    pad_frac: float              # canvas padding around the draft, per side, as a fraction of H
    margin_frac: float           # margin of the final square crop
    out_px: int
    shadow_gray: float           # paper luminance under the shadow
    object_rgb: tuple[float, float, float]   # stand-in when the family has no colour
    boundary_band_px: float      # full-resolution band around the region edge removed from the ink
    footprint_guard_px: float
    outline_px: float            # overlay outline width
    region_rgb: tuple[float, float, float]
    shadow_rgb: tuple[float, float, float]
    erase: str = "outline"       # "outline" (rounds 3/3b) or "body"
    feature_max_frac: float = 0.0  # erase="body": largest kept inner mark, as a share of the region


def erase_body(ink: torch.Tensor, region: torch.Tensor, band_px: float, feature_max_frac: float) -> torch.Tensor:
    """Strokes of ``ink`` to erase: all ink within the grown region except small inner marks."""
    grown, inner = dilate(region, band_px), erode(region, band_px)
    labels, n = label_components(ink & grown)
    areas = component_areas(labels, n)
    limit = feature_max_frac * float(region.sum())
    erased = ink & grown
    for k in range(1, n + 1):
        comp = labels == k
        if float(areas[k]) <= limit and not bool((comp & ~inner).any()):
            erased = erased & ~comp
    return erased


@dataclass(frozen=True)
class MatchPicture:
    composite: torch.Tensor   # (3, out, out)
    lines: torch.Tensor       # (3, out, out)
    overlay: torch.Tensor     # (3, out, out)
    shadow: torch.Tensor      # (1, out, out) cast-shadow coverage in the final frame
    footprint: torch.Tensor   # (1, out, out) object coverage in the final frame
    ink_kept: float           # paper-ink pixels / all ink pixels


def _paint(img: torch.Tensor, mask: torch.Tensor, rgb) -> torch.Tensor:
    c = img.new_tensor(list(rgb)).view(3, 1, 1)
    return img * (1 - mask.float()) + c * mask.float()


def _warp_family(arr: torch.Tensor, t: Transform, k: float, q: int) -> torch.Tensor:
    """arr (C, Hf, Hf) -> (C, q, q) in the padded draft frame (draft-normalised x k = padded)."""
    a = t.scale * _rot(torch.tensor(t.theta)) * k
    theta = torch.cat([a, torch.tensor([[t.tx], [t.ty]])], dim=1)[None].float()
    grid = F.affine_grid(theta, (1, arr.shape[0], q, q), align_corners=False)
    return F.grid_sample(arr[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def _pad(x: torch.Tensor, p: int, value: float) -> torch.Tensor:
    return F.pad(x, (p, p, p, p), value=value)


def _crop_resize(img: torch.Tensor, box: tuple[int, int, int, int], out: int) -> torch.Tensor:
    y0, y1, x0, x1 = box
    return F.interpolate(img[None, :, y0:y1, x0:x1], size=(out, out), mode="bilinear",
                         antialias=True, align_corners=False)[0].clamp(0, 1)


def assemble_match(
    draft: torch.Tensor, region: torch.Tensor, transform: Transform, shadow: torch.Tensor,
    footprint: torch.Tensor, object_rgb: torch.Tensor, crisp: CrispInkSpec, spec: AssembleSpec,
) -> MatchPicture:
    if transform.mirror:
        draft, region = draft.flip(-1), region.flip(-1)
    h = draft.shape[-1]
    ink = crisp_ink(draft, crisp)
    reg = F.interpolate(region[None, None].float(), size=(h, h), mode="nearest")[0, 0] > 0.5
    if spec.erase == "body":
        band = erase_body(ink > 0.5, reg, spec.boundary_band_px, spec.feature_max_frac)
    elif spec.erase == "outline":
        band = dilate(reg, spec.boundary_band_px) & ~erode(reg, spec.boundary_band_px)
    else:
        raise ValueError(f"unknown erase mode {spec.erase!r}")
    pad = int(round(spec.pad_frac * h))
    q = h + 2 * pad
    fam = _warp_family(torch.cat([shadow[None], footprint[None], object_rgb]), transform, q / h, q)
    s, fp, obj = fam[0].clamp(0, 1), fam[1].clamp(0, 1), fam[2:].clamp(0, 1)
    ink_p = _pad(ink.float(), pad, 0.0) > 0.5
    paper_ink = ink_p & ~(_pad(band.float(), pad, 0.0) > 0.5) & ~dilate(fp > 0.5, spec.footprint_guard_px)

    visible = s * (1 - fp)
    comp = (1 - (1 - spec.shadow_gray) * visible).expand(3, -1, -1).clone()
    comp = comp * (1 - paper_ink.float())
    if float(obj.sum()) > 0:
        comp = obj + (1 - fp) * comp
    else:
        comp = _paint(comp, fp, spec.object_rgb)
    lines = (1 - paper_ink.float()).expand(3, -1, -1)
    reg_p = _pad(reg.float(), pad, 0.0) > 0.5

    def ring(m: torch.Tensor) -> torch.Tensor:
        return dilate(m, spec.outline_px / 2) & ~erode(m, spec.outline_px / 2)

    overlay = _paint(_paint(comp, ring(visible > 0.5), spec.shadow_rgb), ring(reg_p), spec.region_rgb)

    content = paper_ink | (s > 0.5) | (fp > 0.5)
    ys, xs = content.nonzero(as_tuple=True)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    side = max(y1 - y0, x1 - x0)
    side = int(math.ceil(side * (1 + 2 * spec.margin_frac)))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    side = min(side, q)
    by = min(max(cy - side // 2, 0), q - side)
    bx = min(max(cx - side // 2, 0), q - side)
    box = (by, by + side, bx, bx + side)
    total = float(ink.sum())
    return MatchPicture(
        composite=_crop_resize(comp, box, spec.out_px),
        lines=_crop_resize(lines, box, spec.out_px),
        overlay=_crop_resize(overlay, box, spec.out_px),
        shadow=_crop_resize(s[None], box, spec.out_px),
        footprint=_crop_resize(fp[None], box, spec.out_px),
        ink_kept=float(paper_ink.sum()) / total if total else 0.0,
    )
