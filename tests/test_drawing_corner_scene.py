import numpy as np
import pytest
import torch

from shadowgen.drawing.constrained_types import InkSpec, PaletteSpec
from shadowgen.drawing.constraint import CompositeConstraint
from shadowgen.drawing.corner_scene import sampling_layers
from shadowgen.drawing.zones import Zones
from shadowgen.scene.layers import SceneLayers

PALETTE = PaletteSpec(paper=1.0, shadow=0.62, object_rgb=(0.8, 0.4, 0.3))
INK = InkSpec(center=0.3, softness_start=0.4, softness_end=0.1)


def _scene() -> SceneLayers:
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 0] = (128, 0, 0, 255)          # straight red 128/255
    shadow = np.zeros((2, 2), np.uint8)
    shadow[0, 0] = 255                     # under the object
    shadow[0, 1] = 255                     # visible cast shadow
    shadow[1, 0] = 128
    return SceneLayers(2, (0.0, 0.0), 4.0, 2.0, -135.0, 15.0, {"kind": "gaussians", "name": "toy"}, rgba, shadow)


def test_sampling_layers_keep_the_object_and_the_shadow():
    layers = sampling_layers(_scene(), 2)
    assert layers.canvas.size_px == 2 and layers.light.elevation_deg == 15.0
    assert layers.footprint[0, 0, 0] == pytest.approx(1.0)
    assert layers.footprint[0, 0, 1] == pytest.approx(0.0)
    assert layers.shadow[0, 0, 0] == pytest.approx(1.0)       # coverage under the object survives
    assert layers.shadow[0, 0, 1] == pytest.approx(1.0)
    assert layers.shadow[0, 1, 0] == pytest.approx(128 / 255)
    assert layers.object_rgb[0, 0, 0] == pytest.approx(128 / 255)
    assert layers.object_rgb[:, 0, 1].abs().sum() == 0        # no colour where there is no object
    zones = Zones.from_layers(layers)
    assert float(zones.obj[0, 0, 1]) == 0
    assert float(zones.shadow[0, 0, 1]) == pytest.approx(1.0)
    assert float(zones.shadow[0, 0, 0]) == pytest.approx(0.0)  # object covers its own contact


def test_sampling_layers_resize_and_reject_bad_size():
    layers = sampling_layers(_scene(), 4)
    assert layers.shadow.shape == (1, 4, 4) and layers.object_rgb.shape == (3, 4, 4)
    assert float(layers.object_rgb[0, 0, 0]) > 0.2
    with pytest.raises(ValueError):
        sampling_layers(_scene(), 0)


def test_projection_keeps_a_real_object_and_inks_the_shadow():
    layers = sampling_layers(_scene(), 2)
    zones = Zones.from_layers(layers)
    constraint = CompositeConstraint(zones, PALETTE, INK, object_image=layers.object_rgb)
    out = constraint.project(torch.zeros(3, 2, 2), 1.0)
    assert out[0, 0, 0] == pytest.approx(128 / 255)   # object colour, not the stand-in and not ink
    assert out[:, 0, 0].tolist()[1:] == [0.0, 0.0]
    assert float(out[0, 0, 1]) < 0.02                  # dark shadow pixel stays ink
