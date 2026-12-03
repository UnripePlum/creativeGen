import math

import torch

from shadowgen.scene.primitives import build_solid, sample_points
from shadowgen.scene.shadow import cast_shadow, fit_canvas, world_to_pixel
from shadowgen.scene.types import DirectionalLight, PaperCanvas

SPACING = 0.02
CANVAS = PaperCanvas(size_px=256, extent=6.0, center_xy=(-1.0, 0.0))


def _extent_world(mask: torch.Tensor, axis: int) -> float:
    """Covered span (world units) along columns (axis=1, x) or rows (axis=0, y)."""
    m = mask[0].bool()
    idx = torch.nonzero(m.any(dim=1 - axis)).flatten()
    return (int(idx.max()) - int(idx.min()) + 1) * CANVAS.extent / CANVAS.size_px


def _centroid_world(mask: torch.Tensor) -> tuple[float, float]:
    rc = torch.nonzero(mask[0].bool()).float()
    r, c = rc[:, 0].mean(), rc[:, 1].mean()
    px = CANVAS.extent / CANVAS.size_px
    x = CANVAS.center_xy[0] - CANVAS.extent / 2 + (float(c) + 0.5) * px
    y = CANVAS.center_xy[1] + CANVAS.extent / 2 - (float(r) + 0.5) * px
    return x, y


def _sphere_layers(az: float, el: float):
    pts = sample_points(build_solid({"kind": "sphere", "radius": 1.0}), SPACING)
    return cast_shadow(pts, DirectionalLight(az, el), CANVAS, point_radius=0.75 * SPACING)


def test_sphere_45deg_shadow_is_expected_ellipse():
    layers = _sphere_layers(0.0, 45.0)
    tol = 3 * CANVAS.extent / CANVAS.size_px
    # Light from +x: shadow ellipse centred at x = -1, semi-axes r/sin(45) along x and r along y.
    assert abs(_extent_world(layers.shadow, 1) - 2 / math.sin(math.radians(45))) < tol
    assert abs(_extent_world(layers.shadow, 0) - 2.0) < tol
    cx, cy = _centroid_world(layers.shadow)
    assert abs(cx + 1.0) < tol and abs(cy) < tol


def test_footprint_radius_and_centre():
    layers = _sphere_layers(0.0, 45.0)
    tol = 3 * CANVAS.extent / CANVAS.size_px
    assert abs(_extent_world(layers.footprint, 1) - 2.0) < tol
    assert abs(_extent_world(layers.footprint, 0) - 2.0) < tol
    cx, cy = _centroid_world(layers.footprint)
    assert abs(cx) < tol and abs(cy) < tol
    area = float(layers.footprint.sum()) * (CANVAS.extent / CANVAS.size_px) ** 2
    assert abs(area - math.pi) / math.pi < 0.05


def test_raster_orientation_row0_is_plus_y():
    # Light from +y (azimuth 90): the shadow goes to -y, i.e. towards the bottom rows.
    layers = _sphere_layers(90.0, 45.0)
    _, cy = _centroid_world(layers.shadow)
    assert cy < -0.5
    rows = torch.nonzero(layers.shadow[0].bool())[:, 0].float().mean()
    assert rows > CANVAS.size_px / 2


def test_world_to_pixel_centres():
    c = PaperCanvas(size_px=4, extent=4.0, center_xy=(0.0, 0.0))
    rc = world_to_pixel(torch.tensor([[-1.5, 1.5], [1.5, -1.5]]), c)
    assert torch.allclose(rc, torch.tensor([[0.0, 0.0], [3.0, 3.0]]))


def test_fit_canvas_contains_shadow_with_margin():
    pts = sample_points(build_solid({"kind": "sphere", "radius": 1.0}), 0.05)
    light = DirectionalLight(0.0, 45.0)
    c = fit_canvas(pts, light, 128, margin_frac=0.1)
    layers = cast_shadow(pts, light, c, point_radius=0.04)
    m = torch.maximum(layers.shadow, layers.footprint)[0]
    border = int(0.1 * 128 / 1.2) - 2
    assert m[:border].sum() == 0 and m[-border:].sum() == 0
    assert m[:, :border].sum() == 0 and m[:, -border:].sum() == 0


def test_mug_and_bottle_build_and_stand_on_paper():
    mug = {"kind": "mug", "radius": 0.5, "height": 1.0, "handle_major_radius": 0.25,
           "handle_minor_radius": 0.06, "handle_height_frac": 0.5}
    bottle = {"kind": "bottle", "body_radius": 0.4, "body_height": 1.2, "shoulder_height": 0.3,
              "neck_radius": 0.12, "neck_height": 0.5}
    for spec in (mug, bottle, {"kind": "torus", "major_radius": 0.6, "minor_radius": 0.2},
                 {"kind": "cone", "radius_bottom": 0.5, "height": 1.0}):
        pts = sample_points(build_solid(spec), 0.04)
        assert pts.shape[0] > 100
        assert float(pts[:, 2].min()) >= 0.0
    mug_pts = sample_points(build_solid(mug), 0.02)
    assert float(mug_pts[:, 1].max()) > 0.5 + 0.25  # handle sticks out on +y
