"""CPU checks for the flat box rasterizer."""

import pytest
import torch

from shadowgen.object3d.cameras import perspective_topdown_camera
from shadowgen.scene.cubes import FACE_SHADE, rasterize_boxes
from shadowgen.scene.types import PaperCanvas


def test_top_face_is_brighter_than_the_sides():
    assert FACE_SHADE[(0, 0, 1)] > FACE_SHADE[(1, 0, 0)] > FACE_SHADE[(0, 0, -1)]


def test_topdown_box_paints_its_color_at_the_centre():
    canvas = PaperCanvas(64, 2.0, (0.0, 0.0))
    camera = perspective_topdown_camera(canvas, 4.0)
    parts = [{"origin": [-0.25, -0.25, 0.0], "size": [0.5, 0.5, 0.3], "color": [0.8, 0.2, 0.2]}]
    rgb, alpha = rasterize_boxes(parts, camera, yaw_deg=0.0, pivot_xy=(0.0, 0.0))
    assert float(alpha[32, 32]) > 0.9
    assert rgb[:, 32, 32].tolist() == pytest.approx([0.8, 0.2, 0.2], abs=0.02)
    assert int((alpha > 0.5).sum()) > 50
