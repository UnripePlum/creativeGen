"""CPU-only checks: camera conventions, view labels, fractal dimension, grounding, primitive init."""

import math

import pytest
import torch

from shadowgen.object3d.cameras import orbit_cameras, topdown_ortho_camera
from shadowgen.object3d.fractal import box_counting_dimension, contour
from shadowgen.object3d.gaussians import activate, init_ellipsoid
from shadowgen.object3d.ground import apply_vertical_shift, ground_offset
from shadowgen.object3d.prompts import view_labels
from shadowgen.scene.types import PaperCanvas


def _project(cams, point):
    p = torch.tensor([*point, 1.0])
    cam = (cams.viewmats[0] @ p)[:3]
    if cams.model == "pinhole":
        uvw = cams.Ks[0] @ (cam / cam[2])
        return uvw[:2], cam[2]
    return (cams.Ks[0][:2, :2] @ cam[:2]) + cams.Ks[0][:2, 2], cam[2]


def test_orbit_camera_looks_at_target_with_z_up():
    target = (0.1, -0.2, 0.3)
    cams = orbit_cameras(torch.tensor([30.0]), torch.tensor([20.0]), torch.tensor([2.5]),
                         torch.tensor([40.0]), target, 64)
    uv, depth = _project(cams, target)
    assert torch.allclose(uv, torch.tensor([32.0, 32.0]), atol=1e-4) and depth > 0
    uv_up, _ = _project(cams, (target[0], target[1], target[2] + 0.2))
    assert uv_up[1] < 32.0  # world +z is up in the image


def test_topdown_camera_matches_raster_convention():
    canvas = PaperCanvas(size_px=8, extent=4.0, center_xy=(1.0, -1.0))
    cam = topdown_ortho_camera(canvas, height=10.0)
    i, j = 2, 5
    x = 1.0 - 2.0 + (j + 0.5) * 0.5
    y = -1.0 + 2.0 - (i + 0.5) * 0.5
    uv, depth = _project(cam, (x, y, 0.0))
    assert torch.allclose(uv, torch.tensor([j + 0.5, i + 0.5]), atol=1e-5) and depth == pytest.approx(10.0)


def test_view_labels():
    spec = {"front_half_angle_deg": 45, "back_half_angle_deg": 45, "overhead_min_elevation_deg": 60}
    labels = view_labels(torch.tensor([0.0, 90.0, 180.0, -170.0, 10.0]), torch.tensor([0.0, 0.0, 0.0, 10.0, 70.0]), spec)
    assert labels == ["front", "side", "back", "back", "overhead"]


def test_fractal_dimension_of_line_and_filled_square_contour():
    line = torch.zeros(256, 256, dtype=torch.bool)
    line[128, :] = True
    assert box_counting_dimension(line, [2, 4, 8, 16, 32]) == pytest.approx(1.0, abs=0.02)
    square = torch.zeros(256, 256, dtype=torch.bool)
    square[64:192, 64:192] = True
    edge = contour(square)
    assert int(edge.sum()) == 4 * 128 - 4
    # coarse boxes share corners of the ring, so a smooth closed curve reads slightly above 1
    assert box_counting_dimension(edge, [2, 4, 8, 16, 32]) == pytest.approx(1.0, abs=0.1)
    assert math.isnan(box_counting_dimension(torch.zeros(8, 8, dtype=torch.bool), [2, 4]))


def test_ellipsoid_init_rests_on_paper_and_grounding_is_robust():
    spec = {"num_points": 2000, "radii": [0.4, 0.4, 0.3], "center_xy": [0.0, 0.0], "scale": 0.01,
            "opacity": 0.9, "color": [0.8, 0.8, 0.8], "color_jitter": 0.0}
    params = init_ellipsoid(spec, torch.Generator().manual_seed(0), "cpu")
    g = activate(params)
    assert g.means[:, 2].min() >= 0.0 and g.means[:, 2].max() <= 0.6
    with torch.no_grad():
        params["means"][:, 2] += 0.5
        params["means"][0, 2] = -3.0  # a stray floater below the paper must not decide the floor
    dz = ground_offset(params, 0.5, 0.01)
    assert 0.45 < dz < 0.6
    apply_vertical_shift(params, dz)
    assert float(torch.quantile(params["means"][:, 2], 0.5)) > 0.2


def test_suppress_outside_makes_only_outside_gaussians_transparent():
    from shadowgen.object3d.bounds import suppress_outside

    params = {"means": torch.tensor([[0.0, 0.0, 0.3], [1.0, 0.0, 0.3], [0.0, 0.0, -0.5], [0.0, 0.0, 2.0]]),
              "opacities": torch.zeros(4), "scales": torch.tensor([[0.0, -5.0, -5.0]] * 4)}
    spec = {"center_xy": [0.0, 0.0], "radius": 0.5, "z_min": 0.0, "z_max": 1.0, "outside_opacity": 0.001,
            "max_scale": 0.05}
    assert suppress_outside(params, spec) == 3
    assert params["opacities"][0] == 0.0
    assert torch.allclose(torch.sigmoid(params["opacities"][1:]), torch.full((3,), 0.001))
    assert torch.allclose(params["scales"].exp().max(), torch.tensor(0.05)) and params["scales"][0, 1] == -5.0
