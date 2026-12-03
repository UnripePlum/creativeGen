import torch

from shadowgen.drawing.allowance import ink_allowance
from shadowgen.drawing.constrained_types import FarInkSpec
from shadowgen.drawing.zones import Zones
from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers


def test_allowance_fades_with_distance_and_is_zero_on_object():
    n = 128
    shadow = torch.zeros(1, n, n)
    shadow[:, 50:70, 20:60] = 1
    foot = torch.zeros(1, n, n)
    foot[:, 55:65, 55:65] = 1
    z = Zones.from_layers(ShadowLayers(PaperCanvas(n, 1.0, (0.0, 0.0)), DirectionalLight(0, 20), shadow, foot))
    a = ink_allowance(z, FarInkSpec(near_frac=0.05, far_frac=0.25, grid_px=64, steps=8))
    assert a[0, 60, 30] == 1.0                       # inside the shadow
    assert a[0, 60, 60] == 0.0                       # object
    assert a[0, 47, 30] > 0.9                        # just outside the edge
    mid, far = a[0, 60 - 20, 30], a[0, 5, 30]
    assert 0.0 < float(mid) < 0.9 and float(far) == 0.0
