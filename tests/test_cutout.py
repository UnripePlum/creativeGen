import math

import torch

from shadowgen.match.fit import warp_image
from shadowgen.object3d import cutout

SPEC = cutout.CutoutSpec(anchor="bottom", width=1.0, max_height=0.8, elevation_deg=30.0, min_elevation_deg=10.0,
                         thickness_frac=0.2, num_points=3000, scale=0.02, opacity=0.5, color=(0.8, 0.8, 0.8),
                         color_jitter=0.0, bounds_margin=0.1)


def body(size=96):
    """A tilted ellipse (the erased body) with a bump: no symmetry the checks could hide behind."""
    rr, cc = torch.meshgrid(torch.arange(size).float(), torch.arange(size).float(), indexing="ij")
    u, v = (cc - 48) * math.cos(0.5) + (rr - 50) * math.sin(0.5), -(cc - 48) * math.sin(0.5) + (rr - 50) * math.cos(0.5)
    return ((u / 34) ** 2 + (v / 16) ** 2 <= 1) | (((cc - 30) ** 2 + (rr - 30) ** 2) <= 36)


def test_pixel_world_round_trip_and_contact_at_the_bottom_end():
    region = body()
    lay = cutout.layout(region, SPEC)
    rows, cols = region.nonzero(as_tuple=True)
    x, y = cutout.world_of_pixels(lay, cols.float(), rows.float())
    c2, r2 = cutout.pixels_of_world(lay, x, y)
    assert torch.allclose(c2, cols.float(), atol=1e-3) and torch.allclose(r2, rows.float(), atol=1e-3)
    assert float(x.min()) == 0.0
    assert float(rows[x.argmin()]) > float(rows.float().mean())          # contact end is the lower one
    assert lay.height <= SPEC.max_height + 1e-6 and float(y.max() - y.min()) <= SPEC.width + 1e-6


def test_the_sheet_casts_the_region():
    region = body()
    lay = cutout.layout(region, SPEC)
    g = cutout.init_sheet(lay, region, SPEC, torch.Generator().manual_seed(0), "cpu")
    m = g["means"].detach()
    sx = m[:, 0] + m[:, 2] / math.tan(math.radians(lay.elevation_deg))   # shadow on the paper
    cols, rows = cutout.pixels_of_world(lay, sx, m[:, 1])
    front = m[:, 0] > -0.05 * lay.thickness                               # the face towards the shadow
    inside = region[rows.round().long().clamp(0, 95), cols.round().long().clamp(0, 95)]
    assert front.any() and inside[front].float().mean() > 0.97


def test_target_on_canvas_matches_the_transform_used_for_compositing():
    region = body()
    lay = cutout.layout(region, SPEC)
    cv = cutout.canvas(lay, 128, 0.1)
    target = cutout.target_on(lay, region, cv)
    warped = warp_image(region[None].float(), cutout.transform(lay, region.shape[-1], cv), cv.size_px)
    inter = ((warped > 0.5) & (target > 0.5)).sum()
    union = ((warped > 0.5) | (target > 0.5)).sum()
    assert float(inter) / float(union) > 0.95
