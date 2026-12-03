from shadowgen.hidden.sampler import HiddenSampleSpec


def test_weight_is_full_then_fades_to_zero_at_stop():
    s = HiddenSampleSpec.from_mapping({"steps": 40, "guidance_scale": 7.5, "stop_frac": 0.7, "ramp_frac": 0.4})
    assert s.weight(0.0) == 1.0 and abs(s.weight(0.3) - 1.0) < 1e-6
    assert abs(s.weight(0.5) - 0.5) < 1e-6
    assert s.weight(0.7) == 0.0 and s.weight(0.9) == 0.0
    hard = HiddenSampleSpec.from_mapping({"steps": 40, "guidance_scale": 7.5, "stop_frac": 0.5})
    assert hard.weight(0.49) == 1.0 and hard.weight(0.5) == 0.0
