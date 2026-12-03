import math

import pytest
import torch

from shadowgen.drawing.assemble import assemble
from shadowgen.drawing.base_image import build_base, shadow_edge
from shadowgen.drawing.constrained_types import BaseSpec, InkSpec, PaletteSpec
from shadowgen.drawing.constraint import CompositeConstraint
from shadowgen.drawing.ink import ink_strength
from shadowgen.drawing.zones import Zones
from shadowgen.scene.framing import frame_canvas, shadow_area
from shadowgen.scene.primitives import build_solid, sample_points
from shadowgen.scene.shadow import cast_shadow, shadow_offset_per_height
from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers

N = 64
PALETTE = PaletteSpec(paper=1.0, shadow=0.62, object_rgb=(0.8, 0.4, 0.3))
INK = InkSpec(center=0.3, softness_start=0.4, softness_end=0.1)


def _zones():
    shadow = torch.zeros(1, N, N)
    shadow[:, 16:48, 8:40] = 1
    foot = torch.zeros(1, N, N)
    foot[:, 16:28, 32:44] = 1
    layers = ShadowLayers(PaperCanvas(N, 1.0, (0.0, 0.0)), DirectionalLight(0.0, 20.0), shadow, foot)
    return Zones.from_layers(layers)


def _gray(v):
    return torch.full((3, N, N), float(v))


@pytest.mark.parametrize("progress", [0.0, 0.5, 1.0])
def test_projection_rules(progress):
    z = _zones()
    c = CompositeConstraint(z, PALETTE, INK)
    shadow_px, paper_px = (0, 40, 16), (0, 4, 4)
    # gray stays gray inside the shadow; mid-gray outside becomes paper
    out = c.project(_gray(0.62), progress)
    assert out[shadow_px] == pytest.approx(0.62, abs=1e-5)
    assert out[paper_px] == pytest.approx(1.0, abs=1e-5)
    # dark stays ink in both zones
    out = c.project(_gray(0.02), progress)
    assert out[shadow_px] < 0.02 and out[paper_px] < 0.02
    # object zone: stand-in colour, never ink
    assert torch.allclose(out[:, 20, 36], torch.tensor([0.8, 0.4, 0.3]))
    # white stays paper / gray
    out = c.project(_gray(1.0), progress)
    assert out[shadow_px] == pytest.approx(0.62) and out[paper_px] == pytest.approx(1.0)


def test_constraint_rejects_ink_band_reaching_the_shadow():
    with pytest.raises(ValueError):
        CompositeConstraint(_zones(), PALETTE, InkSpec(center=0.5, softness_start=0.4, softness_end=0.1))


def test_ink_strength_soft_and_hard():
    lum = torch.tensor([[[0.0, 0.3, 0.6]]])
    assert ink_strength(lum, 0.3, 0.0).tolist() == [[[1.0, 0.0, 0.0]]]
    soft = ink_strength(lum, 0.3, 0.4)
    assert soft[0, 0, 0] == 1 and soft[0, 0, 1] == pytest.approx(0.5) and soft[0, 0, 2] == 0


def test_assembly_and_edge_band_removal():
    z = _zones()
    decoded = build_base(BaseSpec("fill_outline", outline_px=4, outline_value=0.05), z, PALETTE)
    decoded[:, 30:32, 18:20] = 0.0   # an eye inside the shadow
    decoded[:, 56:58, 20:30] = 0.0   # a leg line on the paper, clear of the edge band
    kept = assemble(decoded, z, PALETTE, INK, edge_band_px=0)
    edge = shadow_edge(z, 2)
    assert float((kept.ink * edge).sum()) > 0          # outline read as ink without band removal
    cleaned = assemble(decoded, z, PALETTE, INK, edge_band_px=4)
    assert float((cleaned.ink * edge).sum()) == 0      # outline removed along the shadow edge
    assert cleaned.ink[0, 30, 18] == 1 and cleaned.ink[0, 56, 25] == 1  # eye and leg survive
    assert float((cleaned.ink * z.obj).sum()) == 0
    assert torch.allclose(cleaned.composite[:, 30, 18], torch.zeros(3))
    assert cleaned.composite[0, 40, 12] == pytest.approx(0.62)
    assert cleaned.lines[0, 40, 12] == pytest.approx(1.0) and cleaned.lines[0, 30, 18] == 0
    assert 0 < cleaned.ink_in_shadow < 0.05 and 0 < cleaned.ink_on_paper < 0.05


def test_frame_canvas_target_fraction_corner_and_margin():
    pts = sample_points(build_solid({"kind": "sphere", "radius": 0.5}), 0.02)
    light = DirectionalLight(35.0, 20.0)
    r = 0.015
    c = frame_canvas(pts, light, 256, target_shadow_frac=0.15, margin_frac=0.05, point_radius=r, tie_sign=-1)
    layers = cast_shadow(pts, light, c, r)
    frac = float((layers.shadow * (1 - layers.footprint)).mean())
    assert frac == pytest.approx(0.15, rel=0.1)
    cover = torch.maximum(layers.shadow, layers.footprint)[0]
    m = int(0.05 * 256) - 2
    assert cover[:m].sum() == 0 or cover[-m:].sum() == 0
    assert cover[:, :m].sum() == 0 or cover[:, -m:].sum() == 0
    # shadow goes to -x,-y (light from +x,+y): the object sits in the top-right corner
    rows, cols = torch.nonzero(layers.footprint[0].bool(), as_tuple=True)
    assert rows.float().mean() < 256 / 3 and cols.float().mean() > 2 * 256 / 3
    assert shadow_offset_per_height(light)[0] < 0


def test_frame_canvas_fits_when_target_is_too_large():
    pts = sample_points(build_solid({"kind": "sphere", "radius": 0.5}), 0.02)
    light = DirectionalLight(0.0, 20.0)
    c = frame_canvas(pts, light, 128, target_shadow_frac=0.9, margin_frac=0.05, point_radius=0.015, tie_sign=-1)
    assert c.extent > math.sqrt(shadow_area(pts, light, 0.015) / 0.9)
    layers = cast_shadow(pts, light, c, 0.015)
    cover = torch.maximum(layers.shadow, layers.footprint)[0]
    assert cover[:, 0].sum() == 0 and cover[:, -1].sum() == 0
