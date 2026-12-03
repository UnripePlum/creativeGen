import torch

from shadowgen.drawing.ink import luminance
from shadowgen.drawing.place import kept_ink, square_content


def _disk(n, cx, cy, r):
    yy, xx = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def test_square_content_drops_a_dark_page_frame():
    image = torch.ones(3, 80, 80)
    image[:, :3] = 0
    image[:, -3:] = 0
    image[:, :, :3] = 0
    image[:, :, -3:] = 0
    image[:, 40:44, 30:50] = 0
    canvas = square_content(image, edge_frac=0.08, ink_threshold=0.4, pad_frac=0.05, frame_frac=0.04)
    assert canvas.shape[-2] == canvas.shape[-1]
    assert float(luminance(canvas)[:, :2].min()) > 0.9
    assert float((luminance(canvas) < 0.4).float().sum()) > 0


def test_kept_ink_leaves_the_eye_and_the_leg_and_drops_the_body_outline():
    n = 64
    region = _disk(n, 32, 32, 16)
    shadow = _disk(n, 32, 32, 18)
    eye = _disk(n, 32, 30, 2)
    leg = torch.zeros(n, n, dtype=torch.bool)
    leg[48:60, 31:33] = True
    outline = _disk(n, 32, 32, 16) & ~_disk(n, 32, 32, 13)
    ink = outline | eye | leg
    keep = kept_ink(ink, region, shadow, torch.zeros(n, n, dtype=torch.bool), band_px=3, max_feature_frac=0.08)
    assert bool(keep[30, 32])          # the eye, on the shadow
    assert bool(keep[54, 32])          # the leg, on the paper
    assert not bool(keep[32, 47])      # body outline on the shadow
    assert float(keep[outline].float().mean()) < 0.05
