"""scene.layers contract and the perspective top-down camera (CPU only)."""

import numpy as np
import pytest
import torch

from shadowgen.object3d.cameras import topdown_ortho_camera
from shadowgen.object3d.scene_layers import (corner_framing, framing_azimuth, light_azimuth_for,
                                             perspective_topdown_camera, window_extent)
from shadowgen.scene.layers import SceneLayers, load_layers, save_layers
from shadowgen.scene.types import PaperCanvas


def _layers(h=8):
    rgba = np.zeros((h, h, 4), np.uint8)
    rgba[2:4, 2:4] = (100, 50, 20, 200)
    return SceneLayers(h, (0.5, -0.5), 4.0, 3.0, 225.0, 35.0, {"kind": "gaussians", "name": "x"}, rgba,
                       np.full((h, h), 7, np.uint8))


def test_layers_round_trip_and_validation(tmp_path):
    save_layers(tmp_path / "a", _layers())
    back = load_layers(tmp_path / "a")
    assert back.window_center_xy == (0.5, -0.5) and back.camera_height == 3.0
    assert np.array_equal(back.object_rgba, _layers().object_rgba)
    bad = _layers()
    bad.object_rgba[0, 0] = (10, 0, 0, 5)  # not premultiplied
    with pytest.raises(ValueError):
        save_layers(tmp_path / "b", bad)


def _project(cam, point):
    p = torch.tensor([*point, 1.0])
    c = (cam.viewmats[0] @ p)[:3]
    if cam.model == "pinhole":
        return (cam.Ks[0] @ (c / c[2]))[:2]
    return cam.Ks[0][:2, :2] @ c[:2] + cam.Ks[0][:2, 2]


@pytest.mark.parametrize("height", [1.0, 3.0, 12.0])
def test_perspective_camera_keeps_paper_in_paper_space_and_shows_sides(height):
    window = PaperCanvas(64, 4.0, (1.0, 2.0))
    persp, ortho = perspective_topdown_camera(window, height), topdown_ortho_camera(window, height)
    for pt in [(0.0, 1.0, 0.0), (2.5, 3.7, 0.0), (1.0, 2.0, 0.0)]:
        assert torch.allclose(_project(persp, pt), _project(ortho, pt), atol=1e-4)
    base, top = _project(persp, (0.0, 1.0, 0.0)), _project(persp, (0.0, 1.0, 0.5))
    centre = torch.tensor([32.0, 32.0])
    assert (top - centre).norm() > (base - centre).norm()  # raised points move away from the centre


def test_corner_framing_points_shadow_to_centre():
    spec = {"image_px": 256, "placement": [-0.3, -0.3], "mode": "size_fraction", "size_fraction": 0.25}
    extent = window_extent(spec, 1.0, 0.0)
    window = corner_framing((0.2, 0.1), extent, spec)
    assert window.extent == pytest.approx(4.0)
    assert window.center_xy == pytest.approx((0.2 + 1.2, 0.1 + 1.2))
    assert light_azimuth_for(spec["placement"]) == pytest.approx(-135.0)  # shadow to the upper right
    assert framing_azimuth(spec) == pytest.approx(-135.0)
    assert framing_azimuth({**spec, "light_azimuth_deg": -90}) == -90
    shadow_spec = {"mode": "shadow_fraction", "target_shadow_frac": 0.25}
    assert window_extent(shadow_spec, 1.0, 4.0) == pytest.approx(4.0)  # 4 units^2 is a quarter of 4 x 4
