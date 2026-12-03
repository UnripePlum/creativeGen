"""Keep the eye and the strokes that stick out of a drawn body.

The cast shadow stands in for the body, so the body outline is dropped. What stays is a
round eye and a few strokes that leave the body and end at a tip (a beak, a leg, a tail).
A ground line fails that test: where it meets a leg the walk turns, and the walk that
started on the body stops there.

Thinning is the parallel algorithm of Zhang and Suen (1984). Limb picking runs at
``working_px`` and is scaled back up.

Contract
--------
``StrokeSpec`` holds the knobs. ``outward_marks(ink, region, spec) -> (eyes, limbs)``,
both bool (H, W). ``untangle(ink, region, spec) -> bool (H, W)`` replaces a crossed
scribble outside the region with at most ``max_strokes`` strokes whose tips point
different ways, and drops a scrap that never reaches the region.
``eyes`` are the largest thick round blob that survives erosion, or, when none does,
compact interior components no larger than ``max_feature_frac`` of the region.
``limbs`` follow the skeleton from a free tip back to the body. The walk continues
through junctions. It keeps only the piece attached to the body, and stops at the first
turn sharper than ``corner_deg`` (so a ground line, which meets a leg at a corner, is
left out). A piece is kept when its tip is at least ``min_reach_px`` from the region,
its length is between ``min_length_px`` and ``max_length_px``, and at least
``min_align`` of it is at least half that reach from the region. Tips must connect to
the region through the skeleton, starting within ``attach_px``. At most ``max_strokes``
pieces, farthest tip first. What is returned is the original ink within ``width_px`` of
those pieces (and of the eye), so the pen stroke is kept and the ground line is not.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from shadowgen.drawing.components import component_areas, dilate, erode, label_components

_NBR = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


@dataclass(frozen=True)
class StrokeSpec:
    width_px: int
    max_feature_frac: float
    min_compact: float
    min_align: float
    min_reach_px: float
    min_length_px: int
    max_length_px: int
    max_strokes: int
    attach_px: float
    corner_deg: float
    working_px: int = 400
    knot_tips: int = 6
    min_sep_deg: float = 8.0


def _neighbors(img: np.ndarray):
    padded = np.pad(img, 1)
    return (
        padded[:-2, 1:-1], padded[:-2, 2:], padded[1:-1, 2:], padded[2:, 2:],
        padded[2:, 1:-1], padded[2:, :-2], padded[1:-1, :-2], padded[:-2, :-2],
    )


def thin(mask: torch.Tensor) -> torch.Tensor:
    """Zhang-Suen skeleton. ``mask`` is bool (H, W); the result is bool (H, W)."""
    img = mask.detach().cpu().numpy().astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2, p3, p4, p5, p6, p7, p8, p9 = _neighbors(img)
            count = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            ring = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            turns = np.zeros_like(img)
            for i in range(8):
                turns += ((ring[i] == 0) & (ring[i + 1] == 1)).astype(np.uint8)
            if step == 0:
                kill = (count >= 2) & (count <= 6) & (turns == 1) & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                kill = (count >= 2) & (count <= 6) & (turns == 1) & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            kill &= img == 1
            if kill.any():
                img[kill] = 0
                changed = True
    return torch.from_numpy(img.astype(bool))


def _compact_marks(ink: torch.Tensor, region: torch.Tensor, spec: StrokeSpec) -> torch.Tensor:
    interior = ink & erode(region, 1)
    labels, n = label_components(interior)
    if n == 0:
        return torch.zeros_like(ink)
    cap = max(1.0, spec.max_feature_frac * float(region.sum()))
    areas = component_areas(labels, n)
    keep = torch.zeros_like(ink)
    for i in range(1, n + 1):
        area = float(areas[i])
        if area > cap or area < 4:
            continue
        comp = labels == i
        ys, xs = torch.where(comp)
        box = (int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1)
        if area / max(box, 1) >= spec.min_compact:
            keep |= comp
    return keep


def _thick_eyes(ink: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """The pupil is the thick round blob left after thin pen strokes have eroded away."""
    inside = erode(region, 6)
    if not bool(inside.any()):
        return torch.zeros_like(ink)
    for radius in (16, 12, 8, 5):
        survived = erode(ink, radius) & inside
        labels, n = label_components(survived)
        if n == 0:
            continue
        areas = component_areas(labels, n)
        best = None
        for i in range(1, n + 1):
            area = float(areas[i])
            if not 40 <= area <= 2500:
                continue
            comp = labels == i
            ys, xs = torch.where(comp)
            box = (int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1)
            compact = area / max(box, 1)
            if compact < 0.35:
                continue
            # The pupil is the largest blob that is still this thick, not the roundest knot.
            if best is None or area > best[0]:
                best = (area, comp)
        if best is not None:
            return dilate(best[1], 4) & region
    return torch.zeros_like(ink)


def _resize(mask: torch.Tensor, side: int) -> torch.Tensor:
    if mask.shape[-1] == side:
        return mask
    return F.interpolate(mask.float()[None, None], (side, side), mode="nearest")[0, 0] > 0.5


def _chebyshev(region: np.ndarray) -> np.ndarray:
    """Distance in pixel steps to the nearest True pixel, 8-connectivity."""
    h, w = region.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    dist[region] = 0
    edge = region & ~erode(torch.from_numpy(region), 1).numpy()
    wave = deque((int(y), int(x)) for y, x in np.argwhere(edge))
    while wave:
        y, x = wave.popleft()
        nxt = dist[y, x] + 1
        for dy, dx in _NBR:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] < 0:
                dist[ny, nx] = nxt
                wave.append((ny, nx))
    return dist


def _skel_neighbors(y: int, x: int, skel: np.ndarray) -> list[tuple[int, int]]:
    h, w = skel.shape
    return [
        (y + dy, x + dx) for dy, dx in _NBR
        if 0 <= y + dy < h and 0 <= x + dx < w and skel[y + dy, x + dx]
    ]


def _turn(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> float:
    ang = math.atan2(b[0] - a[0], b[1] - a[1]) - math.atan2(c[0] - b[0], c[1] - b[1])
    return abs((ang + math.pi) % (2 * math.pi) - math.pi)


def _degree(skel: np.ndarray) -> np.ndarray:
    s = skel.astype(np.uint8)
    padded = np.pad(s, 1)
    h, w = s.shape
    deg = np.zeros((h, w), dtype=np.int32)
    for dy, dx in _NBR:
        deg += padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return deg


def _geodesic(skel: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Steps along the skeleton from the nearest seed. Unreached pixels stay -1."""
    geo = np.full(skel.shape, -1, dtype=np.int32)
    wave = deque((int(y), int(x)) for y, x in np.argwhere(seeds))
    for y, x in wave:
        geo[y, x] = 0
    while wave:
        y, x = wave.popleft()
        nxt = geo[y, x] + 1
        for ny, nx in _skel_neighbors(y, x, skel):
            if geo[ny, nx] < 0:
                geo[ny, nx] = nxt
                wave.append((ny, nx))
    return geo


def _downhill(tip: tuple[int, int], geo: np.ndarray, skel: np.ndarray) -> list[tuple[int, int]]:
    """From a tip back toward the body, through junctions, along decreasing geodesic."""
    path = [tip]
    seen = {tip}
    cur = tip
    while geo[cur] > 0:
        nxts = [p for p in _skel_neighbors(cur[0], cur[1], skel) if p not in seen and geo[p] == geo[cur] - 1]
        if not nxts:
            break
        cur = nxts[0]
        path.append(cur)
        seen.add(cur)
    path.reverse()
    return path


def _until_corner(path: list[tuple[int, int]], corner: float) -> list[tuple[int, int]]:
    """Prefix of a body-to-tip path, cut at the first sharp turn."""
    window = 6
    if len(path) < 2 * window:
        return path
    for i in range(2 * window, len(path)):
        if _turn(path[i - 2 * window], path[i - window], path[i]) > corner:
            return path[: i - window + 1]
    return path


def _branch_limbs(ink: torch.Tensor, region: torch.Tensor, spec: StrokeSpec) -> torch.Tensor:
    """Strokes that leave the body along the ink and end at a tip."""
    skel = thin(ink).numpy()
    reg = region.numpy()
    out = np.zeros(skel.shape, dtype=bool)
    if not skel.any() or not reg.any():
        return torch.from_numpy(out)
    dist = _chebyshev(reg)
    band = max(1, int(round(spec.attach_px)))
    seeds = skel & ~reg & (dist > 0) & (dist <= band)
    if not seeds.any():
        return torch.from_numpy(out)
    geo = _geodesic(skel & ~reg, seeds)
    corner = math.radians(spec.corner_deg)
    reach = float(spec.min_reach_px)
    found: list[tuple[int, np.ndarray, np.ndarray]] = []
    tips = np.argwhere(((_degree(skel) == 1) & (geo >= 0)))
    for y, x in tips:
        y, x = int(y), int(x)
        if dist[y, x] < reach:
            continue
        path = _until_corner(_downhill((y, x), geo, skel), corner)
        if not spec.min_length_px <= len(path) <= spec.max_length_px:
            continue
        ys = np.fromiter((p[0] for p in path), dtype=np.int32, count=len(path))
        xs = np.fromiter((p[1] for p in path), dtype=np.int32, count=len(path))
        tip = int(dist[ys[-1], xs[-1]])
        if tip < reach or float((dist[ys, xs] >= reach * 0.5).mean()) < spec.min_align:
            continue
        found.append((tip, ys, xs))
    found.sort(key=lambda item: item[0], reverse=True)
    kept = 0
    for _, ys, xs in found:
        if float(out[ys, xs].mean()) > 0.5:
            continue
        out[ys, xs] = True
        kept += 1
        if kept >= spec.max_strokes:
            break
    return torch.from_numpy(out)


def _limbs(ink: torch.Tensor, region: torch.Tensor, spec: StrokeSpec) -> torch.Tensor:
    if not bool(ink.any()):
        return torch.zeros_like(ink)
    side = min(int(spec.working_px), int(ink.shape[-1]))
    scale = side / float(ink.shape[-1])
    small = StrokeSpec(
        width_px=max(1, round(spec.width_px * scale)) if spec.width_px else 0,
        max_feature_frac=spec.max_feature_frac, min_compact=spec.min_compact, min_align=spec.min_align,
        min_reach_px=max(4.0, spec.min_reach_px * scale),
        min_length_px=max(4, round(spec.min_length_px * scale)),
        max_length_px=max(8, round(spec.max_length_px * scale)),
        max_strokes=spec.max_strokes, attach_px=spec.attach_px * scale,
        corner_deg=spec.corner_deg, working_px=side,
    )
    marks = _branch_limbs(_resize(ink, side), _resize(region, side), small)
    if side == ink.shape[-1]:
        return marks
    return F.interpolate(marks.float()[None, None], ink.shape[-2:], mode="nearest")[0, 0] > 0.5


def erase_ground(ink: torch.Tensor, region: torch.Tensor, spec: StrokeSpec) -> torch.Tensor:
    """Remove the part of a stroke that turns away from the body.

    ``ink`` and ``region`` are bool (H, W). Strokes that run out of the region and then
    turn sharply (a leg that meets a ground line) lose the piece after the turn. Short
    hooks are kept. Ink on the region, such as an eye, is kept whole.
    """
    ink = ink.bool()
    region = region.bool()
    outside = ink & ~region
    if not bool(outside.any()) or not bool(region.any()):
        return ink
    side = min(int(spec.working_px), int(ink.shape[-1]))
    scale = side / float(ink.shape[-1])
    small_out = _resize(outside, side).numpy()
    small_reg = _resize(region, side).numpy()
    skel = thin(torch.from_numpy(small_out)).numpy()
    if not skel.any():
        return ink
    dist = _chebyshev(small_reg)
    band = max(2, int(round(spec.attach_px * scale)))
    seeds = skel & (dist <= band)
    if not bool(seeds.any()):
        return ink
    geo = _geodesic(skel, seeds)
    corner = math.radians(spec.corner_deg)
    min_len = max(4, int(round(spec.min_length_px * scale)))
    ground = np.zeros_like(skel, dtype=bool)
    kept = np.zeros_like(skel, dtype=bool)
    tips = np.argwhere((_degree(skel) == 1) & (geo >= 0))
    for y, x in tips:
        full = _downhill((int(y), int(x)), geo, skel)
        if not full or geo[full[0]] > band:
            continue
        prefix = _until_corner(full, corner)
        for py, px in prefix:
            kept[py, px] = True
        if len(full) - len(prefix) < min_len:
            continue
        for py, px in full[len(prefix):]:
            ground[py, px] = True
    if not ground.any():
        return ink
    radius = max(1, int(round((spec.width_px or 3) * scale)))
    drop_s = dilate(torch.from_numpy(ground), radius) & ~dilate(torch.from_numpy(kept), radius)
    drop = F.interpolate(drop_s.float()[None, None], ink.shape[-2:], mode="nearest")[0, 0] > 0.5
    if spec.width_px:
        drop = dilate(drop, spec.width_px)
    # A turn next to the body must not eat the eye or any other mark on the body.
    return (ink & region) | (ink & ~region & ~drop)


def _angle(tip: tuple[int, int], origin: tuple[float, float]) -> float:
    return math.degrees(math.atan2(tip[0] - origin[0], tip[1] - origin[1]))


def _sep(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _spread(paths: list[tuple[float, list[tuple[int, int]]]], limit: int, min_sep: float):
    """Up to ``limit`` paths whose tips point different ways. Longest first."""
    ordered = sorted(paths, key=lambda item: len(item[1]), reverse=True)
    chosen: list[tuple[float, list[tuple[int, int]]]] = []
    for ang, path in ordered:
        if len(chosen) >= limit:
            break
        if chosen and min(_sep(ang, kept) for kept, _ in chosen) < min_sep:
            continue
        chosen.append((ang, path))
    return [path for _, path in chosen]


def _bridge(path: list[tuple[int, int]], dist: np.ndarray, steps: int) -> list[tuple[int, int]]:
    """Walk from the path's body end toward the region, so the stroke touches it."""
    y, x = path[0]
    extra = []
    h, w = dist.shape
    for _ in range(steps):
        if dist[y, x] <= 0:
            break
        nbrs = []
        for dy, dx in _NBR:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] < dist[y, x]:
                nbrs.append((int(dist[ny, nx]), ny, nx))
        if not nbrs:
            break
        _, y, x = min(nbrs)
        extra.append((y, x))
    return extra + path


def _component_paths(blob: np.ndarray, dist: np.ndarray, band: int, min_len: int):
    """Skeleton paths of one outside component, from the region out to a tip.

    Thinning runs on the component's box, then coordinates are shifted back.
    """
    ys, xs = np.argwhere(blob).T
    pad = 2
    y0 = max(0, int(ys.min()) - pad)
    x0 = max(0, int(xs.min()) - pad)
    y1 = min(blob.shape[0], int(ys.max()) + 1 + pad)
    x1 = min(blob.shape[1], int(xs.max()) + 1 + pad)
    skel = thin(torch.from_numpy(np.ascontiguousarray(blob[y0:y1, x0:x1]))).numpy()
    local = dist[y0:y1, x0:x1]
    if not skel.any():
        return [], 0
    deg = _degree(skel)
    tips = (deg == 1) & skel
    on = local.copy()
    on[~skel] = 10_000
    near = int(on.min())
    seeds = skel & (local <= max(band, near))
    if near > band:
        seeds = skel & (local <= near + 2)
    if not bool(seeds.any()):
        return [], int(tips.sum())
    geo = _geodesic(skel, seeds)
    origin = np.argwhere(seeds).mean(0)
    found = []
    for y, x in np.argwhere(tips):
        y, x = int(y), int(x)
        if geo[y, x] < 0:
            continue
        path = [(py + y0, px + x0) for py, px in _downhill((y, x), geo, skel)]
        if len(path) < min_len:
            continue
        tip = (y + y0, x + x0)
        found.append((_angle(tip, (float(origin[0]) + y0, float(origin[1]) + x0)), path))
    return found, int(tips.sum())


def untangle(ink: torch.Tensor, region: torch.Tensor, spec: StrokeSpec) -> torch.Tensor:
    """Replace a crossed scribble with a few strokes that leave the body.

    ``ink`` and ``region`` are bool (H, W). Ink on the region is kept. Outside, a
    component whose skeleton has at least ``knot_tips`` tips keeps at most
    ``max_strokes`` of those tips, the ones that point different ways, drawn at
    ``width_px``. A small scrap that stays farther than ``attach_px`` from the region
    is dropped. A simple stroke, including one that only just misses the region, is
    kept as it was drawn.
    """
    ink = ink.bool()
    region = region.bool()
    outside = ink & ~region
    if not bool(outside.any()) or not bool(region.any()):
        return ink
    dist = _chebyshev(region.numpy())
    band = max(2, int(round(spec.attach_px)))
    merge = max(2, band // 2)
    labels, n = label_components(dilate(outside, merge))
    drop = torch.zeros_like(ink)
    pen = torch.zeros_like(ink)
    min_len = max(4, int(spec.min_length_px))
    for i in range(1, n + 1):
        blob = (labels == i) & outside
        if not bool(blob.any()):
            continue
        ys, xs = torch.where(blob)
        dmin = int(dist[ys.numpy(), xs.numpy()].min())
        # A long mark can sit a little off the shadow (a beak drawn just past the head).
        # Only a small scrap that never reaches the body is thrown away.
        scrap_area = max(40, int(spec.min_length_px) * max(int(spec.width_px), 1) * 3)
        if dmin > band and int(blob.sum()) <= scrap_area:
            drop |= blob
            continue
        found, n_tips = _component_paths(blob.numpy(), dist, band, min_len)
        if n_tips < int(spec.knot_tips) or not found:
            continue
        chosen = _spread(found, int(spec.max_strokes), float(spec.min_sep_deg))
        if not chosen:
            continue
        mask = np.zeros(dist.shape, dtype=bool)
        for path in chosen:
            for py, px in _bridge(path, dist, band):
                mask[py, px] = True
        pen |= dilate(torch.from_numpy(mask), max(1, int(spec.width_px) // 2))
        drop |= blob
    kept = (ink & region) | (ink & ~region & ~drop) | (pen & ~region)
    return kept


def outward_marks(ink: torch.Tensor, region: torch.Tensor, spec: StrokeSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """``ink`` and ``region`` are bool (H, W). Returns ``(eyes, limbs)``."""
    ink = ink.bool()
    region = region.bool()
    if not bool(region.any()):
        blank = torch.zeros_like(ink)
        return blank, blank
    blob = _thick_eyes(ink, region)
    paths = _limbs(ink, region, spec)
    radius = int(spec.width_px)
    if bool(blob.any()):
        eyes = ink & region & (dilate(blob, radius) if radius else blob)
        if not bool(eyes.any()):
            eyes = blob
    else:
        eyes = _compact_marks(ink, region, spec)
    near = dilate(paths, radius) if radius and bool(paths.any()) else paths
    limbs = ink & ~region & near
    if not bool(limbs.any()):
        limbs = paths
    return eyes, limbs
