"""Pure parts of stripes.cogen: how the face being generated becomes the stripe picture's target and colour."""
import torch

from shadowgen.stripes.cogen import CoGenSpec, face_hue, face_target


def test_face_target_stretches_then_maps_into_range():
    lum = torch.linspace(0.2, 0.6, 64).view(1, 1, 64).expand(3, 64, 64)
    t = face_target(lum, 0.1, 0.4)
    assert t.shape == (1, 64, 64)
    assert abs(float(t.min()) - 0.1) < 1e-3 and abs(float(t.max()) - 0.4) < 1e-3
    assert bool((t[0, 0, 1:] >= t[0, 0, :-1]).all())                  # order of brightness kept


def test_face_hue_keeps_size_and_has_largest_channel_one():
    img = torch.rand(3, 16, 16)
    hue = face_hue(img, 1.5, 4)
    assert hue.shape == img.shape
    assert torch.allclose(hue.amax(0), torch.ones(16, 16), atol=1e-4)
    assert float(hue.min()) >= 0.0


def test_face_hue_of_flat_colour_is_that_colour_normalised():
    img = torch.tensor([0.8, 0.4, 0.2]).view(3, 1, 1).expand(3, 8, 8)
    hue = face_hue(img, 1.0, 3)
    assert torch.allclose(hue[:, 4, 4], torch.tensor([1.0, 0.5, 0.25]), atol=1e-4)


def test_spec_from_mapping_reads_guided_and_own_fields():
    spec = CoGenSpec.from_mapping({"steps": 4, "guidance_scale": 7.5, "strength": 1.5, "stop_frac": 1.0,
                                   "length": 48, "sigma": 5.0, "motion": "coarse", "tint": 1.0,
                                   "target_range": [0.02, 0.5], "saturation": 1.6, "hue_px": 25})
    assert spec.guided.motion == "coarse" and spec.guided.tint == 1.0
    assert spec.target_range == (0.02, 0.5) and spec.hue_px == 25


def test_face_hue_cut_gives_flat_primaries():
    img = torch.tensor([0.8, 0.6, 0.2]).view(3, 1, 1).expand(3, 8, 8)
    hue = face_hue(img, 1.0, 3, 0.6)
    assert torch.equal(hue[:, 4, 4], torch.tensor([1.0, 1.0, 0.0]))       # yellow
