from pathlib import Path

from shadowgen.soldier.circles import Circle, circle_mask, circles_from_config, circles_from_png, draw_circles


def test_png_round_trip(tmp_path: Path):
    want = [Circle(0.2, 0.5, 0.1), Circle(0.6, 0.4, 0.15)]
    im = draw_circles(want, 512).point(lambda v: 255 - v)  # black discs on white paper
    p = tmp_path / "s.png"
    im.save(p)
    got = circles_from_png(p)
    assert len(got) == 2
    for g, w in zip(got, want):
        assert abs(g.cx - w.cx) < 0.02 and abs(g.cy - w.cy) < 0.02 and abs(g.r - w.r) < 0.02


def test_ring_counts_as_circle(tmp_path: Path):
    im = draw_circles([Circle(0.5, 0.5, 0.3)], 512, outline=True).point(lambda v: 255 - v)
    p = tmp_path / "r.png"
    im.save(p)
    (c,) = circles_from_png(p)
    assert abs(c.r - 0.3) < 0.02


def test_mask_inside_outside():
    m = circle_mask(circles_from_config([{"cx": 0.5, "cy": 0.5, "r": 0.25}]), 128, 0.0)
    assert m.shape == (1, 128, 128)
    assert m[0, 64, 64] == 1.0 and m[0, 5, 5] == 0.0
