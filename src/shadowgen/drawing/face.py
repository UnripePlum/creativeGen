"""Lift an eye and a beak out of a pen drawing and set them on a cast shadow.

The shadow is the animal. The drawing only lends the two marks a shadow cannot
make: a pupil, and a beak that leaves the head onto the paper.

Contract
--------
``FaceSpec`` / ``PlaceFaceSpec`` hold the knobs.
``extract_face(image, spec) -> (eye, beak)``: ``image`` is float (3, H, W) in
[0, 1]. Both masks are bool (H, W). The eye is the thick pupil inside the drawn
body. The beak is the outward stroke nearest that pupil (a split stroke counts
as one when its pieces sit together). Either mask may be empty.
``place_face(eye, beak, visible, footprint, spec) -> bool (H, W)``: the eye
lands on the head and the beak leaves the outline onto the paper, touching the
shadow. When the far end of the shadow is already a thin beak, the head is the
wide part just before that narrowing and the drawn beak continues out from the
tip. Otherwise the head is the visible shadow farthest from the footprint.
Pixels on the footprint are dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from shadowgen.drawing.components import component_areas, dilate, erode, fill_holes, label_components
from shadowgen.drawing.ink import luminance
from shadowgen.drawing.strokes import StrokeSpec, outward_marks, thin


@dataclass(frozen=True)
class FaceSpec:
    ink_threshold: float
    border_frac: float
    body_open_px: int
    beak_reach_px: float
    beak_width_px: int
    strokes: StrokeSpec


@dataclass(frozen=True)
class PlaceFaceSpec:
    eye_frac: float
    beak_frac: float
    head_inset_frac: float
    head_end_frac: float
    min_eye_px: float
    min_beak_px: float


def _centroid(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ys, xs = torch.where(mask)
    return ys.float().mean(), xs.float().mean()


def _ink(image: torch.Tensor, spec: FaceSpec) -> torch.Tensor:
    ink = luminance(image)[0] < spec.ink_threshold
    margin = int(spec.border_frac * min(ink.shape))
    if margin > 0:
        ink = ink.clone()
        ink[:margin] = ink[-margin:] = False
        ink[:, :margin] = ink[:, -margin:] = False
    return ink


def extract_face(image: torch.Tensor, spec: FaceSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """``image`` is (3, H, W). Returns ``(eye, beak)`` bool masks of the same size."""
    ink = _ink(image, spec)
    blank = torch.zeros_like(ink)
    if not bool(ink.any()):
        return blank, blank
    body = fill_holes(ink)
    opened = dilate(erode(body, spec.body_open_px), spec.body_open_px)
    if not bool(opened.any()):
        opened = body
    eyes, limbs = outward_marks(ink, opened, spec.strokes)
    if not bool(eyes.any()):
        return blank, blank
    ey, ex = _centroid(eyes)
    labels, n = label_components(limbs)
    if n == 0:
        return eyes, blank
    areas = component_areas(labels, n)
    near: list[tuple[float, torch.Tensor]] = []
    for i in range(1, n + 1):
        if int(areas[i]) < 8:
            continue
        comp = labels == i
        ys, xs = torch.where(comp)
        dist = torch.sqrt((ys.float() - ey) ** 2 + (xs.float() - ex) ** 2).min()
        near.append((float(dist), comp))
    if not near:
        return eyes, blank
    closest = min(d for d, _ in near)
    cap = min(spec.beak_reach_px, max(closest * 1.8, closest + 8.0))
    beak = torch.zeros_like(ink)
    for dist, comp in near:
        if dist <= cap:
            beak |= comp
    if bool(beak.any()):
        beak = dilate(thin(beak), spec.beak_width_px)
    return eyes, beak


def _axis(visible: torch.Tensor, footprint: torch.Tensor):
    """Unit step from the footprint toward the far tip of the visible shadow, and the tip."""
    fys, fxs = torch.where(footprint)
    if len(fys) == 0:
        fys, fxs = torch.where(visible)
    cy, cx = fys.float().mean(), fxs.float().mean()
    ys, xs = torch.where(visible)
    along_y = ys.float() - cy
    along_x = xs.float() - cx
    dist2 = along_y ** 2 + along_x ** 2
    tip = int(dist2.argmax())
    uy, ux = along_y[tip], along_x[tip]
    norm = torch.sqrt(uy ** 2 + ux ** 2).clamp(min=1.0)
    return cy, cx, ys, xs, uy / norm, ux / norm


def _head_width(ys, xs, cy, cx, uy, ux, end_frac: float) -> tuple[float, float]:
    along = (ys.float() - cy) * uy + (xs.float() - cx) * ux
    far = along >= along.max() * (1.0 - end_frac)
    if int(far.sum()) < 5:
        far = along >= along.median()
    py, px = -ux, uy
    across = (ys.float() - cy) * py + (xs.float() - cx) * px
    width = float(across[far].max() - across[far].min())
    reach = float(along.max())
    return max(width, 1.0), reach


def _paper_run(y: int, x: int, dy: float, dx: float, blocked: torch.Tensor, limit: int) -> int:
    """Steps from (y, x) along (dy, dx) while the pixel stays on the canvas and off ``blocked``."""
    h, w = blocked.shape
    ny, nx = float(y), float(x)
    run = 0
    for _ in range(limit):
        ny += dy
        nx += dx
        iy, ix = int(round(ny)), int(round(nx))
        if not (0 <= iy < h and 0 <= ix < w) or bool(blocked[iy, ix]):
            break
        run += 1
    return run


def _beak_anchor(head: torch.Tensor, eye_y: float, eye_x: float, uy: float, ux: float,
                visible: torch.Tensor) -> tuple[float, float, float, float, int]:
    """Boundary point nearest the eye that still has paper for a beak, and its outward step.

    The crown, straight out along the neck, loses when the page ends there. Among points
    with room on the paper, the one closest to the eye is the mouth.
    """
    hy, hx = _centroid(head)
    edge = head & ~erode(head, 1)
    ys, xs = torch.where(edge)
    if len(ys) == 0:
        ys, xs = torch.where(head)
    step = max(1, len(ys) // 500)
    scored = []
    for y, x in zip(ys[::step].tolist(), xs[::step].tolist()):
        vy, vx = y - float(hy), x - float(hx)
        norm = math.hypot(vy, vx)
        if norm < 1.0:
            continue
        vy, vx = vy / norm, vx / norm
        run = _paper_run(y, x, vy, vx, visible, 240)
        dist = math.hypot(y - eye_y, x - eye_x)
        forward = abs(vy * float(uy) + vx * float(ux))
        scored.append((run, dist, forward, float(y), float(x), vy, vx))
    room = [s for s in scored if s[0] >= 16 and s[2] < 0.85]
    pool = room or [s for s in scored if s[0] >= 16] or scored
    if not pool:
        return eye_y, eye_x, float(uy), float(ux), 0
    _run, _dist, _fwd, y, x, vy, vx = min(pool, key=lambda s: (s[1], -s[0]))
    return y, x, vy, vx, int(_run)


def _inside(y: float, x: float, uy: float, ux: float, visible: torch.Tensor) -> tuple[float, float]:
    """Step back along the axis until (y, x) sits on the visible shadow."""
    h, w = visible.shape
    for _ in range(max(h, w)):
        iy, ix = int(round(y)), int(round(x))
        if 0 <= iy < h and 0 <= ix < w and bool(visible[iy, ix]):
            return y, x
        y -= float(uy)
        x -= float(ux)
    return y, x


def _pull_onto(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Translate ``mask`` so its nearest pixel lands on ``target``."""
    if not bool(mask.any()) or not bool(target.any()):
        return mask
    h, w = target.shape
    dist = torch.full((h, w), -1, dtype=torch.int32)
    dist[target] = 0
    wave = [(int(y), int(x)) for y, x in zip(*torch.where(target & ~erode(target, 1)))]
    if not wave:
        wave = [(int(y), int(x)) for y, x in zip(*torch.where(target))]
    head = 0
    while head < len(wave):
        y, x = wave[head]
        head += 1
        nxt = int(dist[y, x]) + 1
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and int(dist[ny, nx]) < 0:
                dist[ny, nx] = nxt
                wave.append((ny, nx))
    my, mx = torch.where(mask)
    d = dist[my, mx]
    i = int(d.argmin())
    if int(d[i]) <= 0:
        return mask
    y, x = int(my[i]), int(mx[i])
    for _ in range(int(d[i])):
        step = None
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and int(dist[ny, nx]) < int(dist[y, x]):
                step = (ny, nx)
                break
        if step is None:
            break
        y, x = step
    sy, sx = y - int(my[i]), x - int(mx[i])
    out = torch.zeros_like(mask)
    ny, nx = my + sy, mx + sx
    ok = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    out[ny[ok], nx[ok]] = True
    return out


def _stamp(mask: torch.Tensor, src_y: float, src_x: float, theta: float, scale: float,
           dst_y: float, dst_x: float, shape: tuple[int, int]) -> torch.Tensor:
    out = torch.zeros(shape, dtype=torch.bool)
    ys, xs = torch.where(mask)
    if len(ys) == 0 or scale <= 0:
        return out
    y = ys.float() - src_y
    x = xs.float() - src_x
    c, s = math.cos(theta), math.sin(theta)
    yr = scale * (s * x + c * y)
    xr = scale * (c * x - s * y)
    pad = 2.0
    y0 = max(0, int(torch.floor(yr.min()).item() + dst_y) - int(pad))
    y1 = min(shape[0], int(torch.ceil(yr.max()).item() + dst_y) + int(pad) + 1)
    x0 = max(0, int(torch.floor(xr.min()).item() + dst_x) - int(pad))
    x1 = min(shape[1], int(torch.ceil(xr.max()).item() + dst_x) + int(pad) + 1)
    if y0 >= y1 or x0 >= x1:
        return out
    gy, gx = torch.meshgrid(torch.arange(y0, y1), torch.arange(x0, x1), indexing="ij")
    dy = gy.float() - dst_y
    dx = gx.float() - dst_x
    sy = (-s * dx + c * dy) / scale + src_y
    sx = (c * dx + s * dy) / scale + src_x
    syi = sy.round().long()
    sxi = sx.round().long()
    h, w = mask.shape
    ok = (syi >= 0) & (syi < h) & (sxi >= 0) & (sxi < w)
    hit = torch.zeros_like(ok)
    hit[ok] = mask[syi[ok], sxi[ok]]
    out[y0:y1, x0:x1] = hit
    return out


def _distance_to(target: torch.Tensor) -> torch.Tensor:
    h, w = target.shape
    dist = torch.full((h, w), -1, dtype=torch.int32)
    dist[target] = 0
    wave = [(int(y), int(x)) for y, x in zip(*torch.where(target & ~erode(target, 1)))]
    if not wave:
        wave = [(int(y), int(x)) for y, x in zip(*torch.where(target))]
    head = 0
    while head < len(wave):
        y, x = wave[head]
        head += 1
        nxt = int(dist[y, x]) + 1
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and int(dist[ny, nx]) < 0:
                dist[ny, nx] = nxt
                wave.append((ny, nx))
    return dist


def _one_curve(mask: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """One stroke from the shadow out to the far tip. A hook at the root is dropped."""
    if not bool(mask.any()):
        return mask
    skel = thin(mask)
    dist = _distance_to(visible)
    ys, xs = torch.where(skel)
    nbr = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    ends = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        n = sum(1 for dy, dx in nbr if 0 <= y + dy < skel.shape[0] and 0 <= x + dx < skel.shape[1]
                and bool(skel[y + dy, x + dx]))
        if n <= 1:
            ends.append((int(dist[y, x]), y, x))
    if not ends:
        return dilate(skel, 1)
    _d, y, x = max(ends)
    path = torch.zeros_like(skel)
    seen = {(y, x)}
    path[y, x] = True
    while int(dist[y, x]) > 1:
        nxt = []
        for dy, dx in nbr:
            ny, nx = y + dy, x + dx
            if (ny, nx) in seen or not (0 <= ny < skel.shape[0] and 0 <= nx < skel.shape[1]):
                continue
            if bool(skel[ny, nx]):
                nxt.append((int(dist[ny, nx]), ny, nx))
        if not nxt:
            break
        _d, y, x = min(nxt)
        seen.add((y, x))
        path[y, x] = True
    return dilate(path, 1)


def _clip_outward(mask: torch.Tensor, visible: torch.Tensor, max_px: int) -> torch.Tensor:
    """The part of ``mask`` that leaves the shadow, no longer than ``max_px``."""
    if not bool(mask.any()):
        return mask
    skel = thin(mask)
    dist = _distance_to(visible)
    ys, xs = torch.where(skel)
    if len(ys) == 0:
        return mask
    i = int(dist[ys, xs].argmin())
    y, x = int(ys[i]), int(xs[i])
    nbr = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    path = torch.zeros_like(skel)
    seen = {(y, x)}
    path[y, x] = True
    for _ in range(max(0, max_px)):
        nxt = []
        for dy, dx in nbr:
            ny, nx = y + dy, x + dx
            if (ny, nx) in seen or not (0 <= ny < skel.shape[0] and 0 <= nx < skel.shape[1]):
                continue
            if bool(skel[ny, nx]):
                nxt.append((int(dist[ny, nx]), ny, nx))
        if not nxt:
            break
        _d, y, x = max(nxt)
        seen.add((y, x))
        path[y, x] = True
    return dilate(path, 1)


def _bin_mask(along: torch.Tensor, lo: float, span: float, n_bins: int, b: int) -> torch.Tensor:
    a0 = lo + span * b / n_bins
    a1 = lo + span * (b + 1) / n_bins
    if b == n_bins - 1:
        return (along >= a0) & (along <= a1)
    return (along >= a0) & (along < a1)


def _thin_beak(visible: torch.Tensor, footprint: torch.Tensor, min_eye_px: float):
    """Where the pupil and the beak tip go when the shadow narrows at the far end.

    A short thin tip is a beak: the pupil stays on the wide part just before it.
    A long neck wide enough to hold a pupil: the pupil sits near the far end of
    that neck, and the tip is still the beak. Returns None when the far end
    stays wide. Tuple is ``(head_y, head_x, tip_y, tip_x, out_y, out_x, head_width)``.
    """
    cy, cx, ys, xs, uy, ux = _axis(visible, footprint)
    along = (ys.float() - cy) * uy + (xs.float() - cx) * ux
    lo, hi = float(along.min()), float(along.max())
    span = hi - lo
    if span < 8:
        return None
    across = (ys.float() - cy) * (-ux) + (xs.float() - cx) * uy
    n_bins = 24
    widths: list[float] = []
    for b in range(n_bins):
        sel = _bin_mask(along, lo, span, n_bins, b)
        widths.append(0.0 if int(sel.sum()) < 6 else float(across[sel].max() - across[sel].min()))
    peak = max(widths) or 1.0
    i = n_bins - 1
    while i >= 0 and widths[i] < 0.38 * peak:
        i -= 1
    neck = list(range(i + 1, n_bins))
    if len(neck) < 2 or i < 1 or len(neck) / n_bins * span < max(12.0, 0.12 * span):
        return None
    neck_w = sorted(widths[b] for b in neck)
    med = neck_w[len(neck_w) // 2]
    if med >= 2.2 * min_eye_px and len(neck) >= 5:
        start = neck[0] + int(len(neck) * 0.62)
        end = neck[-1] - 1
        if end < start:
            start = max(neck[0], end)
        choice = max(range(start, end + 1), key=lambda b: widths[b])
        sel = _bin_mask(along, lo, span, n_bins, choice)
        width = widths[choice]
    else:
        sel = torch.zeros_like(along, dtype=torch.bool)
        for b in (i, i - 1):
            if widths[b] >= 0.38 * peak:
                sel |= _bin_mask(along, lo, span, n_bins, b)
        width = float(across[sel].max() - across[sel].min()) if bool(sel.any()) else 1.0
    if int(sel.sum()) < 5:
        return None
    head_y, head_x = float(ys[sel].float().mean()), float(xs[sel].float().mean())
    tip = int(along.argmax())
    tip_y, tip_x = float(ys[tip]), float(xs[tip])
    norm = math.hypot(tip_y - head_y, tip_x - head_x) or 1.0
    return (head_y, head_x, tip_y, tip_x, (tip_y - head_y) / norm, (tip_x - head_x) / norm, max(width, 1.0))


def place_face(eye: torch.Tensor, beak: torch.Tensor, visible: torch.Tensor, footprint: torch.Tensor,
               spec: PlaceFaceSpec) -> torch.Tensor:
    """Bool ink on the canvas of ``visible``. Empty when the shadow or the eye is empty."""
    canvas = torch.zeros_like(visible)
    if not bool(eye.any()) or not bool(visible.any()):
        return canvas
    thin = _thin_beak(visible, footprint, spec.min_eye_px)
    if thin is not None:
        head_y, head_x, exit_y, exit_x, out_y, out_x, width = thin
        # A step back from the tip, so the pupil sits in the head and not on the beak point.
        head_y, head_x = _inside(
            head_y - out_y * max(6.0, 0.35 * width),
            head_x - out_x * max(6.0, 0.35 * width),
            out_y, out_x, visible)
        paper_px = 0
    else:
        cy, cx, ys, xs, uy, ux = _axis(visible, footprint)
        width, reach = _head_width(ys, xs, cy, cx, uy, ux, spec.head_end_frac)
        along = (ys.float() - cy) * uy + (xs.float() - cx) * ux
        head = torch.zeros_like(visible)
        far = along >= reach * (1.0 - spec.head_end_frac)
        head[ys[far], xs[far]] = True
        if not bool(head.any()):
            head = visible
        hy, hx = _centroid(head)
        head_y, head_x = _inside(float(hy), float(hx), float(uy), float(ux), visible)
        exit_y, exit_x, out_y, out_x, paper_px = _beak_anchor(
            head, head_y, head_x, float(uy), float(ux), visible)
        # The pupil sits in the head, a little further from the mouth than the centroid.
        back_y, back_x = head_y - exit_y, head_x - exit_x
        back = math.hypot(back_y, back_x) or 1.0
        nudge = spec.head_inset_frac * width * 0.2
        head_y, head_x = _inside(head_y + back_y / back * nudge, head_x + back_x / back * nudge,
                                 out_y, out_x, visible)
    ey, ex = _centroid(eye)
    eys, exs = torch.where(eye)
    src_d = float(max(int(eys.max() - eys.min()), int(exs.max() - exs.min()), 1))
    eye_px = max(spec.min_eye_px, spec.eye_frac * width)
    scale = eye_px / src_d
    theta = 0.0
    if bool(beak.any()):
        by, bx = torch.where(beak)
        dist = torch.sqrt((by.float() - ey) ** 2 + (bx.float() - ex) ** 2)
        base = int(dist.argmin())
        far = int(dist.argmax())
        src_y = float(by[far] - by[base])
        src_x = float(bx[far] - bx[base])
        length = math.hypot(src_y, src_x)
        if length > 1.0:
            theta = math.atan2(out_y, out_x) - math.atan2(src_y, src_x)
            beak_px = max(spec.min_beak_px, spec.beak_frac * width)
            if paper_px > 0:
                beak_px = min(beak_px, max(12.0, 0.82 * paper_px))
            else:
                # The shadow already is the beak. The pen only continues it a short way.
                beak_px = min(beak_px, max(spec.min_beak_px, 0.35 * width))
            stamped = _stamp(beak, float(by[base]), float(bx[base]), theta, beak_px / length,
                             exit_y, exit_x, visible.shape)
            curve = _pull_onto(_one_curve(_pull_onto(stamped, visible), visible), visible)
            if paper_px == 0:
                curve = _pull_onto(_clip_outward(curve, visible, int(beak_px)), visible)
            canvas |= curve
    canvas |= _stamp(eye, float(ey), float(ex), theta, scale, head_y, head_x, visible.shape)
    return canvas & ~footprint
