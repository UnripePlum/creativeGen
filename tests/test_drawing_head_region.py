import pytest
import torch

from shadowgen.drawing.head_region import shadow_tip_disk
from shadowgen.drawing.zones import Zones


def _zones():
    obj = torch.zeros(1, 32, 32)
    shadow = torch.zeros(1, 32, 32)
    obj[:, 24:30, 2:8] = 1          # object in the bottom-left
    shadow[:, 4:20, 10:26] = 1      # shadow toward the top-right
    paper = (1 - obj - shadow).clamp(0, 1)
    return Zones(obj, shadow, paper)


def test_tip_disk_sits_on_the_far_end_of_the_shadow():
    disk = shadow_tip_disk(_zones(), 0.4)
    assert disk.shape == (1, 32, 32)
    assert float(disk.sum()) > 0
    # the far corner of the shadow is covered; the object is not
    assert float(disk[0, 4, 25]) == 1
    assert float(disk[0, 26, 4]) == 0
    on_object = disk * _zones().obj
    assert float(on_object.sum()) == 0


def test_tip_disk_rejects_a_non_positive_radius_and_an_empty_shadow():
    empty = Zones(torch.zeros(1, 8, 8), torch.zeros(1, 8, 8), torch.ones(1, 8, 8))
    assert float(shadow_tip_disk(empty, 0.3).sum()) == 0
    with pytest.raises(ValueError):
        shadow_tip_disk(_zones(), 0)
