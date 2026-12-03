"""The chick's beak leaves the far side of the body. The feet leave the bottom."""

import numpy as np

from shadowgen.scene.chick import paint_chick

SPEC = {
    "stroke_div": 26,
    "head_frac": 0.56,
    "head_out": 0.28,
    "head_drop": 0.22,
    "eye_along": 0.30,
    "eye_up": 0.08,
    "eye_frac": 0.16,
    "beak_along": 0.96,
    "beak_drop": 0.06,
    "beak_frac": 0.58,
    "beak_half": 0.18,
    "smile_along": 0.18,
    "smile_drop": 0.22,
    "smile_w": 0.22,
    "smile_h": 0.16,
    "wing_back": 0.28,
    "wing_r": 0.34,
    "foot_frac": 0.46,
    "foot_spread": 0.32,
    "toe_frac": 0.42,
}


def test_beak_passes_the_body_and_feet_drop_below_it():
    h, w = 220, 320
    image = np.full((h, w, 3), 255, np.uint8)
    yy, xx = np.ogrid[:h, :w]
    shadow = (yy - 110) ** 2 / 48**2 + (xx - 150) ** 2 / 70**2 <= 1
    obj = (yy - 100) ** 2 + (xx - 40) ** 2 <= 24**2
    out = paint_chick(image, shadow, obj, SPEC, body_line=True)
    ink = (out < 50).any(axis=2)
    assert ink[:, 230:].any()
    assert ink[170:, 100:220].any()
    assert int(image[:, :, 0].min()) == 255
