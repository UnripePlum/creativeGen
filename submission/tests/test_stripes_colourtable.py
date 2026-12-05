import numpy as np

from shadowgen.stripes.colourtable import Row, region_at, subject_colour_share, table
from shadowgen.stripes.wavebands import RED_FREE


def _photo() -> np.ndarray:
    """4x4 grey photo with a red 2x2 square at the top left (the subject)."""
    p = np.full((3, 4, 4), 0.5, dtype=np.float32)
    p[:, :2, :2] = np.array([0.9, 0.1, 0.1])[:, None, None]
    return p


def test_region_resized_by_nearest():
    r = np.zeros((2, 2), bool)
    r[0, 0] = True
    big = region_at(r, (4, 4))
    assert big[:2, :2].all() and big.sum() == 4


def test_share_counts_only_inside_the_subject():
    pic = np.full((3, 8, 8), 0.5, dtype=np.float32)      # 8x8 picture, region becomes its top-left 4x4
    pic[:, 0, 0] = [1.0, 0.0, 0.0]                         # one red pixel inside the subject
    pic[:, 7, 7] = [1.0, 0.0, 0.0]                         # one red pixel outside: not counted
    share = subject_colour_share(pic, _photo(), RED_FREE, 0.1, 0.1)
    assert share == 1 / 16


def test_table_means_per_fruit_and_stage():
    got = table([Row("Apple", "s1", 0.1), Row("Apple", "s1", 0.3), Row("Apple", "s2", 0.0)])
    assert abs(got[("Apple", "s1")][0] - 0.2) < 1e-9 and got[("Apple", "s1")][1] == 2 and got[("Apple", "s2")] == (0.0, 1)
