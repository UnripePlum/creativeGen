import torch

from shadowgen.zoom import stack


def _rand(n=3, h=64):
    g = torch.Generator().manual_seed(0)
    return torch.rand(n, 3, h, h, generator=g)


def test_chain_becomes_consistent():
    x = stack.make_consistent(_rand(), 4, cyclic=False, rounds=8)
    lo, hi = stack.centre_box(64, 4)
    for i in range(2):
        err = (x[i, :, lo:hi, lo:hi] - stack.down(x[i + 1:i + 2], 4)[0]).abs().mean()
        assert err < 0.02


def test_cyclic_pulls_last_centre_towards_first():
    x0 = _rand()
    lo, hi = stack.centre_box(64, 4)
    before = (x0[2, :, lo:hi, lo:hi] - stack.down(x0[0:1], 4)[0]).abs().mean()
    x = stack.make_consistent(x0, 4, cyclic=True, rounds=8)
    after = (x[2, :, lo:hi, lo:hi] - stack.down(x[0:1], 4)[0]).abs().mean()
    assert after < before


def test_zoom_frame_endpoints():
    x = stack.make_consistent(_rand(), 4, cyclic=False, rounds=8)
    f0 = stack.zoom_frame(x, 0.0, 4, 64)
    assert f0.shape == (3, 64, 64)
    # at s = 0 the view is level 0 except the centre, which shows level 1 (consistent with it)
    assert (f0 - x[0]).abs().mean() < 0.05
    f1 = stack.zoom_frame(x, 1.0, 4, 64)
    lo, hi = stack.centre_box(64, 4)
    edge = (f1[:, :lo] - x[1][:, :lo]).abs().mean()
    assert edge < 0.05
