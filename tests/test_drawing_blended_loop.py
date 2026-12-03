import pytest
import torch

from shadowgen.drawing.blended_loop import blended_sample, schedule
from shadowgen.drawing.types import ResampleSpec

diffusers = pytest.importorskip("diffusers")

SCHED_CFG = {
    "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear",
    "num_train_timesteps": 1000, "set_alpha_to_one": False, "steps_offset": 1,
    "timestep_spacing": "leading", "clip_sample": False, "prediction_type": "epsilon",
}


def _sched():
    return diffusers.DDIMScheduler.from_config(SCHED_CFG)


def _run(init, resample, calls=None, seed=0):
    z = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(123))
    m = torch.zeros(1, 8, 8)
    m[:, :4] = 1

    def eps(x, t):
        if calls is not None:
            calls.append(t)
        return torch.zeros_like(x)

    out = blended_sample(eps, _sched(), z, m, 10, init, resample, torch.Generator().manual_seed(seed))
    return z, m, out


def test_known_region_is_exact_after_last_step():
    z, m, out = _run(None, ResampleSpec(0, 0.0))
    assert torch.allclose(out[:, :, :4], z[:, :, :4])
    assert not torch.allclose(out[:, :, 4:], z[:, :, 4:])
    assert torch.isfinite(out).all()


def test_deterministic_given_seed():
    _, _, a = _run(0.6, ResampleSpec(2, 0.5), seed=7)
    _, _, b = _run(0.6, ResampleSpec(2, 0.5), seed=7)
    assert torch.equal(a, b)


def test_init_strength_shortens_schedule():
    assert len(schedule(_sched(), 10, None)) == 10
    assert len(schedule(_sched(), 10, 0.6)) == 6
    assert schedule(_sched(), 10, 0.6) == schedule(_sched(), 10, None)[4:]


def test_resample_repeats_early_steps():
    calls = []
    _run(None, ResampleSpec(2, 0.5), calls)
    assert len(calls) == 10 + 2 * 5
