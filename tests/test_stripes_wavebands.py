"""Colour bands: shrunk bands keep the colour, and no pixel is redder than it is green or blue."""
import numpy as np
import pytest

from shadowgen.stripes.wavebands import WaveSpec, red_free, wave_bands

SPEC = WaveSpec(bands=8, gain=0.76, offset_base=0.13, offset_swing=0.10, offset_scale=0.26)


def _picture(seed=0, h=24, w=8 * 40):
    return red_free(np.random.default_rng(seed).random((3, h, w)).astype(np.float32))


def test_red_free_lowers_only_red():
    rgb = np.random.default_rng(1).random((3, 5, 8)).astype(np.float32)
    out = red_free(rgb)
    assert np.all(out[0] <= out[1]) and np.all(out[0] <= out[2])
    assert np.array_equal(out[1:], rgb[1:])


def test_band_mean_is_gain_times_colour():
    rgb = _picture()
    out = wave_bands(rgb, SPEC)
    sub = rgb.shape[2] // SPEC.bands
    got = out.reshape(3, rgb.shape[1], SPEC.bands, sub).mean(3)
    want = SPEC.gain * rgb.reshape(3, rgb.shape[1], SPEC.bands, sub).mean(3)
    assert np.abs(got - want).max() < 1e-5


def test_no_pixel_is_red_dominant():
    out = wave_bands(_picture(2), SPEC)
    assert np.all(out[0] <= out[1] + 1e-6) and np.all(out[0] <= out[2] + 1e-6)


def test_width_must_divide_into_bands():
    with pytest.raises(ValueError):
        wave_bands(np.zeros((3, 4, 30), dtype=np.float32), SPEC)
