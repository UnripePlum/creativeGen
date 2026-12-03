"""CPU checks for axis-aligned boxes and the isotropic Gaussian fill."""

import pytest
import torch

from shadowgen.object3d.gaussians import activate, init_box_fill
from shadowgen.scene.primitives import build_solid, sample_points


def test_box_contains_its_interior_and_rejects_the_outside():
    box = build_solid({"kind": "box", "origin": [0.0, 1.0, 2.0], "size": [1.0, 2.0, 3.0]})
    inside = torch.tensor([[0.0, 1.0, 2.0], [1.0, 3.0, 5.0], [0.5, 2.0, 3.0]])
    outside = torch.tensor([[-0.01, 2.0, 3.0], [0.5, 3.01, 3.0], [0.5, 2.0, 5.01]])
    assert bool(box.inside(inside).all())
    assert not bool(box.inside(outside).any())
    lo, hi = box.bounds()
    assert lo == (0.0, 1.0, 2.0) and hi == (1.0, 3.0, 5.0)


def test_unit_box_grid_count():
    pts = sample_points(build_solid({"kind": "box", "origin": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0]}), 0.5)
    assert pts.shape == (8, 3)
    assert float(pts[:, 2].min()) > 0.0


def test_boxes_union_covers_each_part_and_not_the_gap():
    solid = build_solid({"kind": "boxes", "parts": [
        {"origin": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0]},
        {"origin": [2.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0]},
    ]})
    pts = torch.tensor([[0.5, 0.5, 0.5], [2.5, 0.5, 0.5], [1.5, 0.5, 0.5]])
    assert torch.equal(solid.inside(pts), torch.tensor([True, True, False]))


def test_box_fill_matches_spacing_color_and_scale():
    spec = {
        "spacing": 0.5, "scale_frac": 0.4, "opacity": 0.9,
        "parts": [
            {"origin": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0], "color": [0.2, 0.4, 0.6]},
            {"origin": [0.0, 0.0, 1.0], "size": [1.0, 1.0, 1.0], "color": [0.8, 0.3, 0.1]},
        ],
    }
    params = init_box_fill(spec, "cpu")
    g = activate(params)
    assert g.means.shape[0] == 16
    upper = g.means[:, 2] > 1.0
    assert int(upper.sum()) == 8
    assert torch.allclose(g.colors[upper], torch.tensor([0.8, 0.3, 0.1]), atol=1e-5)
    assert torch.allclose(g.scales, torch.full((16, 3), 0.2), atol=1e-5)
    assert torch.allclose(g.opacities, torch.full((16,), 0.9), atol=1e-5)
    assert torch.allclose(g.quats[:, 0], torch.ones(16))


def test_box_fill_rejects_bad_spec():
    ok = {"origin": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0], "color": [0.5, 0.5, 0.5]}
    with pytest.raises(ValueError):
        init_box_fill({"spacing": 0.5, "scale_frac": 0.4, "opacity": 0.9, "parts": []}, "cpu")
    with pytest.raises(ValueError):
        init_box_fill({"spacing": 0.5, "scale_frac": 0.4, "opacity": 1.0, "parts": [ok]}, "cpu")
    with pytest.raises(ValueError):
        bad = {**ok, "size": [0.0, 1.0, 1.0]}
        init_box_fill({"spacing": 0.5, "scale_frac": 0.4, "opacity": 0.9, "parts": [bad]}, "cpu")
