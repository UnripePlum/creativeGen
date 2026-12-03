import torch

from shadowgen.objfirst import select


def test_frame_box_holds_both_masks_with_margin():
    s = torch.zeros(1, 100, 100)
    f = torch.zeros(1, 100, 100)
    s[0, 40:50, 20:60] = 1
    f[0, 45:55, 55:65] = 1
    r0, c0, side = select.frame_box(s, f, 0.25)
    assert side == 45 + 2 * 11
    assert r0 <= 40 and r0 + side >= 55 and c0 <= 20 and c0 + side >= 65


def test_crop_pads_outside_and_resizes():
    img = torch.ones(1, 10, 10)
    out = select.crop(img, (-5, -5, 20), 40, fill=0.0)
    assert out.shape == (1, 40, 40)
    assert out[0, 0, 0] == 0 and out[0, 20, 20] == 1


def test_relative_scores_and_pick_limits():
    raw = torch.tensor([[5.0, 1.0, 0.0], [4.0, 4.0, 4.0], [0.0, 9.0, 0.0], [6.0, 0.0, 0.0]])
    rel = select.relative_scores(raw)
    assert torch.allclose(rel[1], torch.zeros(3))
    picks = select.pick(rel, ["a", "b", "c", "a"], per_object=1, top=5)
    objs = [["a", "b", "c", "a"][r] for r, _, _ in picks]
    assert len(objs) == len(set(objs))
    assert picks[0][0] == 2 and picks[0][1] == 1
