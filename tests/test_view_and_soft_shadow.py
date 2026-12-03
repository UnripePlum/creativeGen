import math

import torch

from shadowgen.object3d.oblique_view import ObliqueSpec, camera, paper_through, view_azimuth
from shadowgen.object3d.soft_shadow import light_disc
from shadowgen.scene.types import DirectionalLight, PaperCanvas


def test_light_disc_starts_at_the_centre_and_stays_within_the_spread():
    lights = light_disc(DirectionalLight(180.0, 30.0), 4.0, 16)
    assert len(lights) == 16 and lights[0] == DirectionalLight(180.0, 30.0)
    for l in lights:
        de = l.elevation_deg - 30.0
        da = (l.azimuth_deg - 180.0) * math.cos(math.radians(30.0))
        assert math.hypot(de, da) <= 4.0 + 1e-6


def test_paper_seen_at_an_angle_keeps_its_centre_and_its_upright_side():
    cv = PaperCanvas(64, 2.0, (0.5, -0.25))
    paper = torch.ones(3, 64, 64)
    paper[:, 28:36, 28:36] = 0.0          # a dark square at the canvas centre
    paper[:, :8, 24:40] = 0.5             # a gray bar at the top edge (world +y)
    spec = ObliqueSpec(elevation_deg=45.0, azimuth_offset_deg=0.0, fov_deg=40.0, fit=1.2, size_px=96)
    view = paper_through(camera(cv, view_azimuth((0.0, 1.0), spec), spec), paper, cv, 1.0)
    assert float(view[:, 46:50, 46:50].mean()) < 0.1                 # centre stays in the middle
    rows = (view[0] - 0.5).abs() < 0.1
    assert rows.any() and float(rows.nonzero()[:, 0].float().mean()) < 40   # "up" on paper is up on screen
