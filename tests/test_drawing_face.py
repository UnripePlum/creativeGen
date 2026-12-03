import torch

from shadowgen.drawing.face import FaceSpec, PlaceFaceSpec, extract_face, place_face
from shadowgen.drawing.strokes import StrokeSpec


def _disk(n, cy, cx, r):
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _ring(n, cy, cx, r, width):
    return _disk(n, cy, cx, r) & ~_disk(n, cy, cx, r - width)


def _spec():
    strokes = StrokeSpec(
        width_px=2, max_feature_frac=0.05, min_compact=0.3, min_align=0.3,
        min_reach_px=8, min_length_px=6, max_length_px=80, max_strokes=4,
        attach_px=6, corner_deg=70, working_px=128,
    )
    return FaceSpec(
        ink_threshold=0.5, border_frac=0.0, body_open_px=8, beak_reach_px=40,
        beak_width_px=1, strokes=strokes,
    )


def _draw():
    n = 128
    image = torch.ones(3, n, n)
    ink = _ring(n, 64, 52, 26, 3)
    ink |= _disk(n, 58, 58, 11)
    ink[60:64, 78:112] = True
    ink[96:124, 50:54] = True
    image[:, ink] = 0
    return image


def test_extract_face_keeps_the_pupil_and_the_beak_and_drops_the_leg():
    eye, beak = extract_face(_draw(), _spec())
    assert bool(eye[58, 58])
    assert bool(beak[60:64, 90:108].any())
    assert not bool(beak[100:120, 48:56].any())
    assert not bool(eye[100, 52])


def test_place_face_puts_the_eye_on_the_shadow_and_the_beak_on_the_paper():
    n = 120
    footprint = _disk(n, 90, 18, 10)
    visible = torch.zeros(n, n, dtype=torch.bool)
    visible[70:100, 30:108] = True
    visible &= ~footprint
    eye = _disk(40, 16, 12, 6)
    beak = torch.zeros(40, 40, dtype=torch.bool)
    beak[15:19, 22:38] = True
    spec = PlaceFaceSpec(
        eye_frac=0.3, beak_frac=1.2, head_inset_frac=0.6, head_end_frac=0.25,
        min_eye_px=10, min_beak_px=16,
    )
    ink = place_face(eye, beak, visible, footprint, spec)
    assert bool(ink.any())
    assert not bool((ink & footprint).any())
    eye_part = ink & visible
    paper_part = ink & ~visible
    assert int(eye_part.sum()) > 20
    assert int(paper_part.sum()) > 15
    # The beak touches the shadow: some paper ink sits next to the visible mask.
    ys, xs = torch.where(paper_part)
    touch = False
    for y, x in zip(ys.tolist(), xs.tolist()):
        y0, y1 = max(0, y - 2), min(n, y + 3)
        x0, x1 = max(0, x - 2), min(n, x + 3)
        if bool(visible[y0:y1, x0:x1].any()):
            touch = True
            break
    assert touch
    # The eye mass is the far head, not back on the footprint.
    ey, ex = torch.where(eye_part)
    assert float(ex.float().mean()) > 70


def test_place_face_puts_the_eye_on_the_wide_head_when_the_shadow_already_has_a_beak():
    n = 160
    visible = torch.zeros(n, n, dtype=torch.bool)
    visible[40:100, 20:90] = True
    visible[62:70, 90:145] = True
    footprint = _disk(n, 70, 16, 8)
    visible &= ~footprint
    eye = _disk(30, 12, 10, 4)
    beak = torch.zeros(30, 30, dtype=torch.bool)
    beak[12:15, 16:28] = True
    spec = PlaceFaceSpec(
        eye_frac=0.2, beak_frac=0.8, head_inset_frac=0.4, head_end_frac=0.2,
        min_eye_px=8, min_beak_px=18,
    )
    ink = place_face(eye, beak, visible, footprint, spec)
    assert not bool((ink & footprint).any())
    on_head = ink & visible & (torch.arange(n)[None, :] < 90)
    assert int(on_head.sum()) > 10
    hy, hx = torch.where(on_head)
    assert float(hx.float().mean()) > 55
    paper = ink & ~visible
    assert int(paper.sum()) > 8
    py, px = torch.where(paper)
    assert float(px.float().mean()) > 140
