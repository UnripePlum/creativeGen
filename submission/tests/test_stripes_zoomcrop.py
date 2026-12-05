import numpy as np
import pytest
from PIL import Image

from shadowgen.stripes.zoomcrop import zoom_crop


def test_each_pixel_becomes_a_block():
    a = np.zeros((4, 4, 3), np.uint8)
    a[1, 2] = [255, 0, 0]
    got = np.asarray(zoom_crop(Image.fromarray(a), (2, 1, 4, 3), 3))
    assert got.shape == (6, 6, 3)
    assert (got[:3, :3] == [255, 0, 0]).all() and (got[3:, 3:] == 0).all()


def test_box_outside_is_refused():
    with pytest.raises(ValueError):
        zoom_crop(Image.new("RGB", (4, 4)), (0, 0, 5, 4), 2)
