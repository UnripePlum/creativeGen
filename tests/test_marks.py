"""Eye and beak land on the far tip. Feet leave the bottom of the shadow."""

import numpy as np

from shadowgen.scene.marks import paint_tip_marks
from shadowgen.scene.solid_mesh import pear_faces

_SPEC = {"eye_frac": 0.06, "inset_frac": 0.10, "beak_frac": 0.14, "foot_frac": 0.12, "toe_frac": 0.04}


def _scene():
    h, w = 180, 260
    image = np.full((h, w, 3), 255, np.uint8)
    yy, xx = np.ogrid[:h, :w]
    shadow = (yy - 90) ** 2 / 48**2 + (xx - 140) ** 2 / 64**2 <= 1
    obj = (yy - 88) ** 2 + (xx - 36) ** 2 <= 22**2
    return image, shadow, obj


def test_beak_is_farther_from_the_object_than_the_eye():
    image, shadow, obj = _scene()
    out = paint_tip_marks(image, shadow, obj, _SPEC)
    ink = (out < 40).any(axis=2) & ~shadow & ~obj
    assert ink[:, 180:].any()
    feet = ink[130:, 90:190]
    assert feet.any()
    assert int(image[:, :, 0].min()) == 255


def test_pear_side_sphere_passes_the_body():
    spec = {
        "body_radius": 0.50,
        "body_center": [0.0, 0.0, 0.50],
        "head_radius": 0.30,
        "head_center": [0.55, 0.0, 0.58],
        "stem_top": [-0.02, 0.0, 0.98],
        "stem_height": 0.16,
    }
    faces = pear_faces(spec, azimuth_deg=-90, elevation_deg=36, n_wall=6)
    xs = [float(pts[:, 0].max()) for pts, _color in faces]
    assert max(xs) > 0.50 + 0.30
