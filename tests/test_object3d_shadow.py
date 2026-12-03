"""Shadow renderer vs. the analytic shadow of a ball (needs CUDA for gsplat)."""

import math

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="gsplat rasterisation needs CUDA")

CENTER = (0.3, -0.2, 0.8)
RADIUS = 0.3
SPACING = 0.02
EXTENT, SIZE = 4.0, 256


def _ball_params():
    from shadowgen.object3d.gaussians import GAUSSIAN_KEYS

    ax = torch.arange(-RADIUS, RADIUS + 1e-9, SPACING)
    grid = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    grid = grid[grid.norm(dim=-1) <= RADIUS - SPACING / 2] + torch.tensor(CENTER)
    n = len(grid)
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1
    raw = {"means": grid, "scales": torch.full((n, 3), math.log(0.6 * SPACING)), "quats": quats,
           "opacities": torch.full((n,), 5.0), "colors": torch.zeros(n, 3)}
    return torch.nn.ParameterDict({k: torch.nn.Parameter(raw[k].cuda()) for k in GAUSSIAN_KEYS})


def _render(params, light):
    from shadowgen.object3d.gaussians import activate
    from shadowgen.object3d.render import RasterSettings
    from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
    from shadowgen.scene.types import PaperCanvas

    canvas = PaperCanvas(SIZE, EXTENT, (0.0, 0.0))
    settings = ShadowSettings(RasterSettings(0.01, 100.0, 0.3), camera_height=10.0)
    return render_shadow_layers(activate(params), light, canvas, settings)


def _ellipse_stats(mask):
    """Centroid and semi-axes (a >= b) with the major axis direction, in world units."""
    i, j = torch.nonzero(mask, as_tuple=True)
    px = EXTENT / SIZE
    x = -EXTENT / 2 + (j.double() + 0.5) * px
    y = EXTENT / 2 - (i.double() + 0.5) * px
    pts = torch.stack([x, y], -1)
    mean = pts.mean(0)
    cov = torch.cov((pts - mean).T)
    evals, evecs = torch.linalg.eigh(cov)
    return mean, 2 * evals.sqrt().flip(0), evecs[:, 1]


@cuda
def test_ball_shadow_matches_analytic_ellipse():
    from shadowgen.scene.types import DirectionalLight

    az, el = 30.0, 45.0
    layers = _render(_ball_params(), DirectionalLight(az, el))
    assert layers.shadow.shape == (1, SIZE, SIZE) and layers.object_rgb.shape == (3, SIZE, SIZE)

    mean, (a, b), major = _ellipse_stats(layers.shadow[0].cpu() > 0.5)
    cot = 1 / math.tan(math.radians(el))
    zc = CENTER[2]
    expected = torch.tensor([CENTER[0] - zc * cot * math.cos(math.radians(az)),
                             CENTER[1] - zc * cot * math.sin(math.radians(az))], dtype=torch.float64)
    px = EXTENT / SIZE
    assert (mean - expected).norm() < 1.5 * px
    assert a == pytest.approx(RADIUS / math.sin(math.radians(el)), rel=0.06)
    assert b == pytest.approx(RADIUS, rel=0.06)
    light_dir = torch.tensor([math.cos(math.radians(az)), math.sin(math.radians(az))], dtype=torch.float64)
    assert abs(float(major @ light_dir)) > 0.99

    fmean, (fa, fb), _ = _ellipse_stats(layers.footprint[0].cpu() > 0.5)
    assert (fmean - torch.tensor(CENTER[:2], dtype=torch.float64)).norm() < 1.5 * px
    assert fa == pytest.approx(RADIUS, rel=0.06) and fb == pytest.approx(RADIUS, rel=0.06)


@cuda
def test_shadow_is_differentiable_in_gaussian_parameters():
    from shadowgen.scene.types import DirectionalLight

    params = _ball_params()
    with torch.no_grad():  # anisotropic, so the covariance depends on the rotation
        params["scales"][:, 0] += 0.5
    layers = _render(params, DirectionalLight(120.0, 35.0))
    layers.shadow.sum().backward()
    for key in ("means", "scales", "quats", "opacities"):
        grad = params[key].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, key
