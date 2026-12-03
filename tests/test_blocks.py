"""A box's shadow reaches the analytic projection of its top corner."""

import pytest
import torch

from shadowgen.scene.blocks import BlockCell, Shade, block_faces, expand_rects, shadow_faces
from shadowgen.scene.shadow import shadow_xy
from shadowgen.scene.types import DirectionalLight


def test_expand_rects_is_half_open():
    cells = expand_rects([{"x0": 0, "x1": 2, "z0": 1, "z1": 3, "kind": "body"}])
    assert [(c.x, c.z) for c in cells] == [(0, 1), (0, 2), (1, 1), (1, 2)]


def test_shadow_face_reaches_the_top_corners():
    light = DirectionalLight(-90.0, 45.0)
    cell = BlockCell(0, 0, "body")
    thick = 1.0
    face = shadow_faces([cell], thick, light, gray=0.6, lift=0.02)[0][0]
    corners = torch.tensor(
        [[ix, iy * thick, iz] for ix in (0, 1) for iy in (0, 1) for iz in (0, 1)],
        dtype=torch.float32,
    )
    projected = shadow_xy(corners, light)
    assert float(face[:, 1].max()) == pytest.approx(float(projected[:, 1].max()), abs=1e-4)
    assert float(face[:, 0].min()) == pytest.approx(float(projected[:, 0].min()), abs=1e-4)


def test_one_cell_has_six_faces():
    light = DirectionalLight(180.0, 40.0)
    faces = block_faces([BlockCell(0, 0, "snout")], 0.4, {"body": (1, 1, 1), "snout": (0.5, 0.2, 0.2)}, light, Shade(0.4, 0.6))
    assert len(faces) == 6
    assert faces[0][0].shape == (4, 3)
