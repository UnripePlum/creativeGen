"""A smooth profile keeps its highest point in the cast shadow."""

import pytest
import torch

from shadowgen.scene.blocks import Shade
from shadowgen.scene.profile import part_polygon, profile_faces, shadow_polygons
from shadowgen.scene.types import DirectionalLight


def test_ellipse_closes_and_rotates():
    points = part_polygon({"shape": "ellipse", "cx": 1, "cz": 2, "rx": 3, "rz": 1, "n": 4, "rot_deg": 90})
    assert len(points) == 4
    assert points[0][0] == pytest.approx(1.0, abs=1e-6)
    assert points[0][1] == pytest.approx(2.0 + 3.0, abs=1e-6)


def test_shadow_reaches_the_top_of_the_ellipse():
    light = DirectionalLight(-90.0, 45.0)
    part = {"kind": "body", "shape": "ellipse", "cx": 0, "cz": 2, "rx": 1, "rz": 1, "n": 16}
    face = shadow_polygons([part], thick=0.0, light=light, gray=0.5, lift=0.02)[0][0]
    assert float(face[:, 1].max()) == pytest.approx(3.0, abs=1e-3)


def test_profile_has_caps_and_sides():
    light = DirectionalLight(-90.0, 30.0)
    part = {"kind": "beak", "shape": "polygon", "points": [(0, 0), (1, 0), (0, 1)]}
    faces = profile_faces([part], 0.4, {"body": (1, 1, 1), "beak": (0.9, 0.7, 0.2)}, light, Shade(0.4, 0.6))
    assert len(faces) == 5
    assert faces[0][0].shape == (3, 3)
    assert torch.allclose(faces[0][0][:, 1], torch.zeros(3))
