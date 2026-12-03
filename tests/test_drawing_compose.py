import torch

from shadowgen.drawing import compose, masks
from shadowgen.drawing.known import build_known
from shadowgen.drawing.types import KnownStyle
from shadowgen.report.summary import summarize
from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers

STYLE = KnownStyle(shadow_gray=0.6, footprint_rgb=(0.3, 0.3, 0.3), stroke_rgb=(0.0, 0.0, 0.0),
                   stroke_px=4, band_px=3, blob_erase_margin_px=2)


def _square(n=64, lo=16, hi=48):
    m = torch.zeros(1, n, n)
    m[:, lo:hi, lo:hi] = 1
    return m


def _layers(n=64):
    shadow = _square(n, 16, 48)
    foot = _square(n, 28, 36)
    return ShadowLayers(PaperCanvas(n, 1.0, (0.0, 0.0)), DirectionalLight(0.0, 45.0), shadow, foot)


def test_to_latent_threshold():
    m = torch.zeros(1, 16, 16)
    m[:, 0:8, 0:2] = 1  # 1/4 of the first 8x8 cell
    lat = masks.to_latent(m, 8, 0.25)
    assert lat.shape == (1, 2, 2)
    assert lat[0, 0, 0] == 1 and lat.sum() == 1
    assert masks.to_latent(m, 8, 0.3).sum() == 0


def test_outline_is_a_ring_of_given_width():
    m = _square()
    ring = masks.outline(m, 4)
    assert ring[0, 32, 32] == 0 and ring[0, 2, 2] == 0
    assert ring[0, 32, 15] == 1 and ring[0, 32, 16] == 1 and ring[0, 32, 17] == 1
    assert ring[0, 32, 12] == 0 and ring[0, 32, 20] == 0


def test_dilate_erode_roundtrip_on_square():
    m = _square()
    assert torch.equal(masks.erode(masks.dilate(m, 2), 2), m)


def test_composite_darkens_lines_and_paints_footprint():
    layers = _layers()
    lines = torch.ones(3, 64, 64)
    lines[:, 5, :] = 0.0  # an ink line across the top
    lines[:, 20, :] = 0.0  # an ink line through the shadow
    out = compose.composite(lines, layers.shadow, layers.footprint, 0.6, (0.3, 0.2, 0.1))
    assert torch.allclose(out[:, 2, 2], torch.ones(3))                 # paper
    assert torch.allclose(out[:, 18, 18], torch.full((3,), 0.6))       # shadowed paper
    assert torch.allclose(out[:, 20, 18], torch.zeros(3))              # ink stays ink
    assert torch.allclose(out[:, 30, 30], torch.tensor([0.3, 0.2, 0.1]))  # footprint
    obj = torch.rand(3, 64, 64)
    out2 = compose.composite(lines, layers.shadow, layers.footprint, 0.6, (0, 0, 0), obj)
    assert torch.allclose(out2[:, 30, 30], obj[:, 30, 30])


def test_known_blob_and_contour():
    layers = _layers()
    blob = build_known("blob", layers, STYLE)
    assert torch.allclose(blob.image[:, 18, 18], torch.full((3,), 0.6))
    assert torch.allclose(blob.image[:, 30, 30], torch.full((3,), 0.3))
    assert blob.blend_mask[0, 18, 18] == 1 and blob.blend_mask[0, 5, 5] == 0
    con = build_known("contour", layers, STYLE)
    assert torch.allclose(con.image[:, 16, 30], torch.zeros(3))       # stroke on the edge
    assert torch.allclose(con.image[:, 24, 24], torch.ones(3))        # no fill inside
    assert con.blend_mask[0, 24, 24] == 0 and con.blend_mask[0, 30, 30] == 1
    assert con.erase_mask[0, 16, 30] == 1


def test_overlay_stroke_and_erase():
    img = torch.full((3, 8, 8), 0.5)
    stroke = torch.zeros(1, 8, 8)
    stroke[:, 3] = 1
    out = compose.overlay_stroke(img, stroke, (0, 0, 0))
    assert out[:, 3].max() == 0 and torch.allclose(out[:, 0], img[:, 0])
    assert compose.erase(img, stroke)[:, 3].min() == 1


def test_summarize_groups():
    rows = [{"m": "a", "x": 1.0}, {"m": "a", "x": 3.0}, {"m": "b", "x": 5.0}]
    s = summarize(rows, ["m"], ["x"])
    assert s[0]["m"] == "a" and s[0]["n"] == 2 and s[0]["x"]["mean"] == 2.0 and s[0]["x"]["std"] == 1.0
    assert s[1]["x"]["std"] == 0.0
