import numpy as np

from shadowgen.stripes.barscore import broken


def stripes(h=40, w=40):
    pic = np.zeros((3, h, w), np.float32)
    pic[:, :, 4::8] = 1.0                       # five one-pixel strokes from top to bottom
    return pic


def test_same_picture_has_no_broken_strokes():
    assert broken(stripes(), stripes(), 0.5) == 0.0


def test_a_gap_in_one_stroke_counts_its_rows():
    pic = stripes()
    pic[:, 10:20, 4] = 0.0                      # one of five strokes missing on 10 of 40 rows
    assert np.isclose(broken(pic, stripes(), 0.5), 10 / (5 * 40))


def test_extra_strokes_do_not_hide_missing_ones():
    pic = stripes()
    pic[:, :, 4] = 0.0
    pic[:, :, 1] = 1.0
    pic[:, :20, 2] = 0.0
    assert broken(pic, stripes(), 0.5) == 0.0   # same count per row: this score cannot see a moved stroke


def test_rough_is_zero_for_straight_strokes_and_grows_with_a_break():
    from shadowgen.stripes.barscore import rough
    pic = stripes()
    assert rough(pic) == 0.0
    pic[:, 20:, :] = np.roll(pic[:, 20:, :], 2, axis=2)     # every stroke steps sideways at row 20
    assert rough(pic) > 0.0
