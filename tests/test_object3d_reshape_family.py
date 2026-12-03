"""Reshape loop and shadow-family export on a synthetic ball of Gaussians (needs CUDA)."""

import math

import numpy as np
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="gsplat rasterisation needs CUDA")


def _ball(center=(0.0, 0.0, 0.35), radius=0.3, spacing=0.04):
    from shadowgen.object3d.gaussians import GAUSSIAN_KEYS

    ax = torch.arange(-radius, radius + 1e-9, spacing)
    pts = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    pts = pts[pts.norm(dim=-1) <= radius] + torch.tensor(center)
    n = len(pts)
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1
    raw = {"means": pts, "scales": torch.full((n, 3), math.log(0.6 * spacing)), "quats": quats,
           "opacities": torch.full((n,), 4.0), "colors": torch.zeros(n, 3)}
    return torch.nn.ParameterDict({k: torch.nn.Parameter(raw[k].cuda()) for k in GAUSSIAN_KEYS})


def _settings():
    from shadowgen.object3d.render import RasterSettings
    from shadowgen.object3d.shadow import ShadowSettings

    return ShadowSettings(RasterSettings(0.01, 100.0, 0.3), camera_height=10.0)


def _reshape_case():
    from shadowgen.object3d.gaussians import activate
    from shadowgen.object3d.shadow import render_shadow_layers
    from shadowgen.object3d.targets import target_mask
    from shadowgen.scene.types import DirectionalLight, PaperCanvas

    params = _ball()
    canvas = PaperCanvas(96, 4.0, (0.0, 0.0))
    light = DirectionalLight(180.0, 35.0)
    shadow_fn = lambda g, c=None: render_shadow_layers(g, light, canvas, _settings(), c).shadow  # noqa: E731
    before = shadow_fn(activate(params)).detach()
    spec_t = {"kind": "ellipses", "items": [{"center_uv": [0.9, 0.3], "axes": [0.6, 0.3], "angle_deg": 20}]}
    target = target_mask(spec_t, canvas, light, before, (0.0, 0.0))
    spec = {"weights": {"match": 1.0, "obj": 0.0},
            "train": {"iterations": 150, "max_minutes": 2, "log_every": 50}}
    return params, shadow_fn, before, target, spec


@cuda
@pytest.mark.parametrize("kind", ["free", "lattice"])
def test_reshape_without_distillation_raises_iou_and_keeps_count(kind):
    from shadowgen.object3d.deformation import FreeDeformation, LatticeDeformation
    from shadowgen.object3d.floaters import floater_stats
    from shadowgen.object3d.gaussians import activate
    from shadowgen.object3d.lattice import Lattice, LatticeBox
    from shadowgen.object3d.reshape import reshape_object
    from shadowgen.object3d.shadow_match import hard_iou

    params, shadow_fn, before, target, spec = _reshape_case()
    reference = {k: v.detach().clone() for k, v in params.items()}
    if kind == "free":
        lrs = {"means": 5e-3, "scales": 5e-3, "quats": 5e-3, "opacities": 2e-2, "colors": 1e-3}
        bounds = {"center_xy": [0.0, 0.0], "radius": 1.0, "z_min": -0.05, "z_max": 1.5,
                  "outside_opacity": 0.001, "max_scale": 0.1}
        deform = FreeDeformation(params, reference, lrs, {"means": 1.0, "scales": 0.1, "opacities": 0.1}, 0.1, bounds)
    else:
        box = LatticeBox.around(reference["means"], torch.sigmoid(reference["opacities"]), 0.5, 0.1)
        deform = LatticeDeformation(reference, Lattice(box, (6, 6, 6), 0.5, True, "cuda"), 1e-2, 0.1, 0.1)
    n = len(params["means"])
    result = reshape_object(deform, None, shadow_fn, target, spec, log=lambda m: None)
    after = shadow_fn(activate(result.params)).detach()
    assert len(result.params["means"]) == n
    assert hard_iou(after, target, 0.5) > hard_iou(before, target, 0.5) + 0.15
    if kind == "lattice":
        stats = floater_stats(result.params["means"], torch.sigmoid(result.params["opacities"]), 0.5, 0.06)
        assert stats["floater_frac"] == 0.0


@cuda
def test_family_is_valid_centred_and_shadow_falls_right():
    from shadowgen.object3d.family_export import render_family
    from shadowgen.object3d.gaussians import activate
    from shadowgen.scene.family import validate

    spec = {"canvas_px": 128, "extent": 4.0, "light_azimuth_deg": 180.0,
            "elevations": {"start": 20, "stop": 40, "count": 2}, "yaws": {"count": 3}}
    params = _ball(center=(0.7, -0.4, 0.35))
    fam = render_family(activate(params), (0.7, -0.4), spec, _settings(), {"kind": "gaussians", "name": "ball"})
    validate(fam)
    assert [(e.elevation_deg, e.yaw_deg) for e in fam.entries][:4] == [(20.0, 0.0), (20.0, 120.0), (20.0, 240.0), (40.0, 0.0)]
    cols = np.arange(128) + 0.5
    foot = fam.footprint[0].astype(np.float64)
    assert (foot.sum(0) * cols).sum() / foot.sum() == pytest.approx(64.0, abs=1.0)  # contact at canvas centre
    assert (foot.sum(1) * cols).sum() / foot.sum() == pytest.approx(64.0, abs=1.0)
    shadow = fam.shadow[0].astype(np.float64)
    assert (shadow.sum(0) * cols).sum() / shadow.sum() > 64.0 + 5  # shadow lies to the right (+x)
    assert fam.object_rgb.dtype == np.uint8 and fam.object_rgb.shape == (6, 128, 128, 3)
