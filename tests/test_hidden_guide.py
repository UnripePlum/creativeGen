import torch

from shadowgen.hidden.guide import GuideSpec, lowpass, make_pattern, pull_low


def test_patterns_are_binary_masks_of_the_right_size():
    for spec in ({"kind": "spiral", "arms": 3, "twist": 1.2}, {"kind": "checker", "cells": 4},
                 {"kind": "rings", "rings": 5}, {"kind": "text", "text": "KAIST", "height_frac": 0.35}):
        p = make_pattern(spec, 128)
        assert p.shape == (1, 128, 128)
        assert 0.05 < float(p.mean()) < 0.95


def test_pull_low_moves_blurred_luminance_to_pattern_and_keeps_detail():
    g = torch.Generator().manual_seed(0)
    img = 0.5 + 0.1 * torch.randn(3, 64, 64, generator=g)
    pat = make_pattern({"kind": "checker", "cells": 2}, 64)
    spec = GuideSpec(sigma_frac=0.05, dark=0.2, light=0.8, strength=1.0)
    out = pull_low(img.clamp(0, 1), pat, spec)
    sigma = spec.sigma_frac * 64
    lum = lowpass(out.mean(0, keepdim=True), sigma)
    target = lowpass(0.2 + 0.6 * pat, sigma)
    assert (lum - target).abs().mean() < 0.03
    high_in = img.clamp(0, 1) - lowpass(img.clamp(0, 1), sigma)
    high_out = out - lowpass(out, sigma)
    assert (high_in - high_out).abs().mean() < 0.03


def test_bold_text_is_darker_and_keep_mean_keeps_brightness():
    thin = make_pattern({"kind": "text", "text": "KAIST", "height_frac": 0.35}, 128)
    bold = make_pattern({"kind": "text", "text": "KAIST", "height_frac": 0.35, "bold": 0.06}, 128)
    assert float(bold.mean()) < float(thin.mean())
    img = torch.full((3, 64, 64), 0.3)
    spec = GuideSpec.from_mapping({"sigma_frac": 0.05, "dark": 0.3, "light": 0.7, "strength": 1.0, "keep_mean": 1.0})
    out = pull_low(img, make_pattern({"kind": "checker", "cells": 2}, 64), spec)
    assert abs(float(out.mean()) - 0.3) < 0.01
    assert float(out.std()) > 0.1


def test_multiply_reaches_the_target_and_keeps_relative_texture():
    g = torch.Generator().manual_seed(0)
    img = (0.5 + 0.1 * torch.randn(3, 64, 64, generator=g)).clamp(0, 1)
    pat = make_pattern({"kind": "checker", "cells": 2}, 64)
    spec = GuideSpec.from_mapping({"sigma_frac": 0.05, "dark": 0.2, "light": 0.8, "strength": 1.0, "multiply": 1.0})
    out = pull_low(img, pat, spec)
    lum = lowpass(out.mean(0, keepdim=True), 0.05 * 64)
    assert (lum - lowpass(0.2 + 0.6 * pat, 0.05 * 64)).abs().mean() < 0.05
    dark = pat[0] < 0.5
    assert float(out[:, dark].std()) > 0.02          # darkened parts are not flat
