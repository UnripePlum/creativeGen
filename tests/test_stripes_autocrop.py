import numpy as np

from shadowgen.stripes.autocrop import AutoCropSpec, subject_box

SPEC = AutoCropSpec(fill=0.5, trim=0.0, min_side=0.2)


def test_empty_region_gives_no_box():
    assert subject_box(np.zeros((10, 10), bool), SPEC) is None


def test_subject_takes_fill_of_a_square_box_centred_on_it():
    region = np.zeros((100, 100), bool)
    region[40:60, 30:50] = True                     # 20 px square, centre (0.4, 0.5)
    left, top, right, bottom = subject_box(region, SPEC)
    assert np.allclose([right - left, bottom - top], 0.4)
    assert np.allclose([(left + right) / 2, (top + bottom) / 2], [0.4, 0.5])


def test_box_stays_inside_the_picture_and_not_below_min_side():
    region = np.zeros((100, 100), bool)
    region[0:4, 96:100] = True                      # tiny, in the corner
    left, top, right, bottom = subject_box(region, SPEC)
    assert np.allclose([right - left, bottom - top], 0.2)
    assert left >= 0 and top >= 0 and right <= 1 + 1e-9 and bottom <= 1 + 1e-9


def test_trim_ignores_stray_pixels():
    region = np.zeros((100, 100), bool)
    region[40:60, 40:60] = True
    region[0, 0] = True
    wide = subject_box(region, SPEC)
    tight = subject_box(region, AutoCropSpec(fill=0.5, trim=0.01, min_side=0.2))
    assert tight[2] - tight[0] < wide[2] - wide[0]
