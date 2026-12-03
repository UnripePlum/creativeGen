"""A face in front of a top-down camera paints its colour."""

import pytest
import torch

from shadowgen.object3d.cameras import perspective_topdown_camera
from shadowgen.scene.faces import rasterize_faces
from shadowgen.scene.types import PaperCanvas


def test_a_quad_on_the_paper_paints_the_centre():
    canvas = PaperCanvas(64, 2.0, (0.0, 0.0))
    camera = perspective_topdown_camera(canvas, 4.0)
    quad = torch.tensor([[-0.3, -0.3, 0.0], [0.3, -0.3, 0.0], [0.3, 0.3, 0.0], [-0.3, 0.3, 0.0]])
    rgb, alpha = rasterize_faces([(quad, (0.2, 0.4, 0.8))], camera)
    assert float(alpha[32, 32]) > 0.9
    assert rgb[:, 32, 32].tolist() == pytest.approx([0.2, 0.4, 0.8], abs=0.01)
