"""A face's shadow reaches the analytic projection of its highest corner."""

import pytest
import torch

from shadowgen.scene.cast import cast_shadow_faces
from shadowgen.scene.shadow import shadow_xy
from shadowgen.scene.types import DirectionalLight


def test_cast_reaches_the_top_corner():
    light = DirectionalLight(-90.0, 45.0)
    quad = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 2.0], [0.0, 0.0, 2.0]])
    face = cast_shadow_faces([(quad, (1.0, 1.0, 1.0))], light, gray=0.5, lift=0.02)[0][0]
    projected = shadow_xy(quad, light)
    assert float(face[:, 1].max()) == pytest.approx(float(projected[:, 1].max()), abs=1e-4)
    assert float(face[0, 2]) == pytest.approx(0.02, abs=1e-6)
