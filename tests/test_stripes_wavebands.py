"""Colour bands: shrunk bands keep the colour, and no pixel shows the subject's own colour."""
import numpy as np
import pytest

from shadowgen.stripes.wavebands import FAMILIES, RED_FREE, WaveSpec, constrain, family_for, red_free, violation_map, violations, wave_bands

SPEC = WaveSpec(bands=8, gain=0.76, offset_base=0.13, offset_swing=0.10, offset_scale=0.26)


def _picture(seed=0, h=24, w=8 * 40):
    return np.random.default_rng(seed).random((3, h, w)).astype(np.float32)


def test_red_free_lowers_only_red():
    rgb = _picture(1, 5, 8)
    out = red_free(rgb)
    assert np.all(out[0] <= out[1]) and np.all(out[0] <= out[2])
    assert np.array_equal(out[1:], rgb[1:])


def test_six_families_cover_six_hues():
    assert sorted(f.subject for f in FAMILIES) == ["blue", "cyan", "green", "magenta", "red", "yellow"]
    assert family_for("red") == RED_FREE
    assert FAMILIES[RED_FREE].colours == "white, cyan, green and blue"       # the teammate's palette
    assert FAMILIES[family_for("yellow")].colours == "white, magenta, cyan and blue"


@pytest.mark.parametrize("family", range(len(FAMILIES)))
def test_each_family_keeps_colour_and_never_shows_its_subject(family):
    rgb = constrain(_picture(family), family)
    assert violations(rgb, family) == 0
    out = wave_bands(rgb, SPEC, family)
    sub = rgb.shape[2] // SPEC.bands
    got = out.reshape(3, rgb.shape[1], SPEC.bands, sub).mean(3)
    want = SPEC.gain * rgb.reshape(3, rgb.shape[1], SPEC.bands, sub).mean(3)
    assert np.abs(got - want).max() < 1e-5
    assert violations(out, family, 1e-6) == 0


def test_yellow_family_has_no_yellow_pixel():
    family = family_for("yellow")
    out = wave_bands(constrain(_picture(7), family), SPEC, family)
    assert np.all(out[2] >= np.maximum(out[0], out[1]) - 1e-6)            # blue never below red or green


def test_violations_counts_pixels_outside():
    rgb = np.zeros((3, 2, 2), dtype=np.float32)
    rgb[0, 0, 0] = 1.0
    assert violations(rgb, RED_FREE) == 0.25


def test_width_must_divide_into_bands():
    with pytest.raises(ValueError):
        wave_bands(np.zeros((3, 4, 30), dtype=np.float32), SPEC)


@pytest.mark.parametrize("family", range(len(FAMILIES)))
def test_pure_uses_only_white_and_the_opposite_colour(family):
    out = wave_bands(constrain(_picture(family + 10), family, pure=True), SPEC, family)
    a, b = FAMILIES[family].others
    assert np.abs(out[a] - out[b]).max() < 1e-5
    assert violations(out, family, 1e-6) == 0


def test_violations_inside_a_region_only():
    photo = np.zeros((3, 2, 2), dtype=np.float32)
    photo[0, 0, 0] = 1.0                                   # one red pixel = the subject region
    region = violation_map(photo, RED_FREE, 0.1)
    assert region.sum() == 1 and region[0, 0]
    drawn = np.zeros((3, 2, 2), dtype=np.float32)
    drawn[0, 1, 1] = 1.0                                   # red outside the region does not count
    assert violations(drawn, RED_FREE, 0.1, where=region) == 0.0
    drawn[0, 0, 0] = 1.0
    assert violations(drawn, RED_FREE, 0.1, where=region) == 1.0
    assert violations(drawn, RED_FREE, 0.1, where=np.zeros((2, 2), dtype=bool)) == 0.0


def test_dataset_with_a_placed_auto_lit_source(tmp_path):
    from PIL import Image
    from shadowgen.stripes.autocast import AutoCastSpec
    from shadowgen.stripes.barpairs import BarPairDataset, Source
    from shadowgen.stripes.faces import placed_colour
    wide = np.full((40, 120, 3), 255, dtype=np.uint8)
    wide[5:35, 10:110] = (220, 30, 30)                     # a red object cut tight, three times wider than tall
    Image.fromarray(wide).save(tmp_path / "red.png")
    tone = {"lo_pct": 0, "hi_pct": 100, "gamma": 1.0}
    photo = placed_colour(tmp_path / "red.png", 64, tone, 0.5, 0.5, 0.5)
    red = (photo[0] > 0.5) & (photo[1] < 0.5)
    ys, xs = np.nonzero(red)
    assert 2.5 < (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1) < 4.5        # proportions kept
    assert photo[:, 0, 0].min() > 0.99                                              # plain white around it
    spec = WaveSpec(16, 0.76, 0.13, 0.10, 0.26, True)
    auto = AutoCastSpec(0.4, 0.5, (0.2, 0.7), 0.08, 0.6)
    data = BarPairDataset([], 64, tone, spec, "p", 0, 8, None,
                          [Source((tmp_path / "red.png",), 1.0, (0.6, 0.9), 1.0)], auto)
    for n in range(4):
        item = data[n]
        assert FAMILIES[item["family"]].subject == "red"                           # chosen from the photo
        assert violations(item["target"].numpy(), item["family"], 1e-5) == 0
        assert torch_equal_shape(item)


def torch_equal_shape(item) -> bool:
    return tuple(item["condition"].shape) == tuple(item["target"].shape) == (3, 64, 64)
