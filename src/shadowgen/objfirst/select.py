"""Object first: pick, among a prompt-made object's shadows, those that already read as an animal.

The object comes from a team prompt (``scripts/run_object_pool.py``); its shadow family
(``scripts/render_shadow_family.py``) holds the shadow under many light elevations and object
yaws. Each shadow is framed (square crop around shadow and footprint, so the object sits near an
edge as in ShadowDraw) and scored by CLIP against the team's subject list; the drawing stage then
draws only the few lines the shadow needs. CLIP only scores here (non-generative).

Contract
--------
``frame_box(shadow, footprint, margin_frac) -> (row0, col0, side)``: the smallest square holding
both masks, grown by ``margin_frac`` x side on every side (may extend past the image).
``crop(img, box, size_px) -> (C, size, size)``: crop (zero-padded outside the image, then ``fill``)
and bilinear resize; masks stay in [0, 1].
``silhouette(shadow) -> (3, H, W)``: the shadow dark on white, for scoring.
``relative_scores(raw) -> (N, S)``: CLIP scores minus each image's mean over subjects, so a
shadow that matches every subject equally (a plain blob) scores zero.
``pick(rel, objects, per_object, top) -> list[(row, subject_index, score)]``: best (shadow,
subject) pairs, at most ``per_object`` per object and one per (object, subject), ``top`` overall.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def frame_box(shadow: torch.Tensor, footprint: torch.Tensor, margin_frac: float) -> tuple[int, int, int]:
    rows, cols = ((shadow > 0.5) | (footprint > 0.5)).reshape(shadow.shape[-2:]).nonzero(as_tuple=True)
    if rows.numel() == 0:
        raise ValueError("empty shadow and footprint")
    r0, r1, c0, c1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
    side = max(r1 - r0, c1 - c0)
    pad = int(round(margin_frac * side))
    full = side + 2 * pad
    return (r0 + r1 - full) // 2, (c0 + c1 - full) // 2, full


def crop(img: torch.Tensor, box: tuple[int, int, int], size_px: int, fill: float = 0.0) -> torch.Tensor:
    r0, c0, side = box
    c, h, w = img.shape
    out = torch.full((c, side, side), float(fill), dtype=img.dtype)
    rr0, cc0 = max(r0, 0), max(c0, 0)
    rr1, cc1 = min(r0 + side, h), min(c0 + side, w)
    out[:, rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = img[:, rr0:rr1, cc0:cc1]
    return F.interpolate(out[None].float(), size=(size_px, size_px), mode="bilinear", align_corners=False)[0]


def silhouette(shadow: torch.Tensor) -> torch.Tensor:
    return (1 - shadow.clamp(0, 1)).expand(3, -1, -1).contiguous()


def relative_scores(raw: torch.Tensor) -> torch.Tensor:
    return raw - raw.mean(dim=1, keepdim=True)


def pick(rel: torch.Tensor, objects: Sequence[str], per_object: int, top: int) -> list[tuple[int, int, float]]:
    order = torch.argsort(rel.flatten(), descending=True)
    s = rel.shape[1]
    count: dict[str, int] = {}
    seen: set[tuple[str, int]] = set()
    out: list[tuple[int, int, float]] = []
    for flat in order.tolist():
        row, subj = divmod(flat, s)
        obj = objects[row]
        if count.get(obj, 0) >= per_object or (obj, subj) in seen:
            continue
        out.append((row, subj, float(rel[row, subj])))
        count[obj] = count.get(obj, 0) + 1
        seen.add((obj, subj))
        if len(out) >= top:
            break
    return out
