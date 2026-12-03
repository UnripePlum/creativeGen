import torch

from shadowgen.drawing.strokes import StrokeSpec, erase_ground, outward_marks, untangle


def _disk(n, cy, cx, r):
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_outward_marks_keep_the_eye_the_beak_and_the_leg_and_drop_the_ground_and_the_outline():
    n = 96
    region = _disk(n, 40, 48, 18)
    eye = _disk(n, 34, 48, 3)
    leg = torch.zeros(n, n, dtype=torch.bool)
    leg[58:90, 47:50] = True
    ground = torch.zeros(n, n, dtype=torch.bool)
    ground[88:91, 48:92] = True
    beak = torch.zeros(n, n, dtype=torch.bool)
    beak[39:42, 66:90] = True
    outline = _disk(n, 40, 48, 18) & ~_disk(n, 40, 48, 15)
    ink = eye | leg | ground | beak | outline
    spec = StrokeSpec(
        width_px=0, max_feature_frac=0.08, min_compact=0.3, min_align=0.7,
        min_reach_px=12, min_length_px=10, max_length_px=80, max_strokes=4,
        attach_px=6, corner_deg=50,
    )
    eyes, limbs = outward_marks(ink, region, spec)
    assert bool(eyes[34, 48])
    assert bool(limbs[70:85, 46:53].any())     # the leg, below the body
    assert bool(limbs[38:43, 72:88].any())     # the beak, to the right
    assert not bool(limbs[88:92, 70:92].any())  # the ground line, running sideways
    assert not bool(limbs[38:43, 28:34].any())  # the body outline
    assert not bool(eyes[40, 31])


def test_erase_ground_keeps_the_eye_the_beak_and_the_leg():
    n = 96
    region = _disk(n, 40, 48, 18)
    eye = _disk(n, 34, 48, 3)
    leg = torch.zeros(n, n, dtype=torch.bool)
    leg[58:90, 47:50] = True
    ground = torch.zeros(n, n, dtype=torch.bool)
    ground[88:91, 48:92] = True
    beak = torch.zeros(n, n, dtype=torch.bool)
    beak[39:42, 66:90] = True
    ink = eye | leg | ground | beak
    spec = StrokeSpec(
        width_px=2, max_feature_frac=0.08, min_compact=0.3, min_align=0.7,
        min_reach_px=12, min_length_px=8, max_length_px=80, max_strokes=4,
        attach_px=6, corner_deg=50, working_px=96,
    )
    cleaned = erase_ground(ink, region, spec)
    assert bool(cleaned[34, 48])                      # the eye stays on the body
    assert bool(cleaned[70:85, 46:53].any())          # the leg
    assert bool(cleaned[38:43, 72:88].any())          # the beak
    assert not bool(cleaned[88:92, 78:92].any())      # the far ground line


def test_untangle_keeps_two_legs_the_eye_and_the_beak_and_drops_the_speck():
    n = 96
    region = torch.zeros(n, n, dtype=torch.bool)
    region[:40, 20:76] = True
    eye = _disk(n, 16, 48, 3)
    beak = torch.zeros(n, n, dtype=torch.bool)
    beak[18:21, 76:94] = True
    left = torch.zeros(n, n, dtype=torch.bool)
    left[40:88, 32:35] = True
    right = torch.zeros(n, n, dtype=torch.bool)
    for t in range(48):
        right[40 + t, 58 + t // 2:61 + t // 2] = True
    middle = torch.zeros(n, n, dtype=torch.bool)
    middle[40:78, 46:49] = True
    bar = torch.zeros(n, n, dtype=torch.bool)
    bar[60:63, 30:80] = True
    spur_a = torch.zeros(n, n, dtype=torch.bool)
    spur_a[60:74, 70:73] = True
    spur_b = torch.zeros(n, n, dtype=torch.bool)
    spur_b[48:61, 38:41] = True
    speck = torch.zeros(n, n, dtype=torch.bool)
    speck[90:93, 4:8] = True
    ink = eye | beak | left | right | middle | bar | spur_a | spur_b | speck
    spec = StrokeSpec(
        width_px=1, max_feature_frac=0.08, min_compact=0.3, min_align=0.7,
        min_reach_px=8, min_length_px=12, max_length_px=80, max_strokes=2,
        attach_px=6, corner_deg=50, working_px=96, knot_tips=6,
    )
    cleaned = untangle(ink, region, spec)
    assert bool(cleaned[16, 48])                 # the eye, on the body
    assert bool(cleaned[19, 86])                 # the beak, a simple stroke
    assert not bool(cleaned[90:93, 4:8].any())   # a scrap that never meets the body
    assert bool(cleaned[74:84, 31:36].any())     # the left leg
    assert bool(cleaned[70:84, 72:86].any())     # the right leg
    assert not bool(cleaned[70:76, 46:49].any())  # the middle stroke of the scribble
