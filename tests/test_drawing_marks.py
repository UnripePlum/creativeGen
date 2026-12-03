import torch

import pytest

from shadowgen.drawing.marks import EyeOnHead, SquareOnShadow, place_eye, place_square


def _disk(n, cy, cx, r):
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_eye_lands_on_the_far_head_and_off_the_footprint():
    n = 160
    body = torch.zeros(n, n, dtype=torch.bool)
    body[50:90, 20:100] = True
    head = _disk(n, 70, 125, 18)
    visible = body | head
    footprint = torch.zeros(n, n, dtype=torch.bool)
    footprint[50:90, 20:40] = True
    eye = place_eye(visible, footprint, EyeOnHead(back_frac=0.06, radius_frac=0.02, snap_frac=0.07))
    assert eye.any()
    assert not (eye & footprint).any()
    assert not (eye & ~visible).any()
    ys, xs = torch.where(eye)
    assert xs.float().mean() > 100
    assert ys.float().mean() > 55
    assert ys.float().mean() < 85


def test_square_sits_inside_the_shadow_at_the_requested_fraction():
    visible = torch.zeros(80, 100, dtype=torch.bool)
    visible[10:70, 20:90] = True
    mark = place_square(visible, SquareOnShadow(0.5, 0.5, 0.1))
    assert mark.any() and not (mark & ~visible).any()
    ys, xs = torch.where(mark)
    assert abs(float(ys.float().mean()) - 39.5) < 2
    assert abs(float(xs.float().mean()) - 54.5) < 2
    assert int(ys.max() - ys.min()) < 20


def test_square_rejects_bad_fractions_and_an_empty_shadow():
    visible = torch.zeros(16, 16, dtype=torch.bool)
    visible[2:12, 2:12] = True
    with pytest.raises(ValueError):
        place_square(visible, SquareOnShadow(1.2, 0.5, 0.1))
    assert not place_square(torch.zeros(8, 8, dtype=torch.bool), SquareOnShadow(0.5, 0.5, 0.1)).any()


def test_empty_shadow_gives_no_eye():
    blank = torch.zeros(32, 32, dtype=torch.bool)
    eye = place_eye(blank, blank, EyeOnHead(0.06, 0.02, 0.07))
    assert not eye.any()
