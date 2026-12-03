import pytest
import torch

from shadowgen.drawing.constrained_loop import LatentBlend, constrained_sample, projected_step, projection_weight
from shadowgen.drawing.constrained_types import BlendSpec, ProjectionSpec
from shadowgen.drawing.ddim_math import eps_from_x0, x0_from_eps
from shadowgen.drawing.types import ResampleSpec

diffusers = pytest.importorskip("diffusers")

SCHED_CFG = {
    "beta_start": 0.00085, "beta_end": 0.012, "beta_schedule": "scaled_linear",
    "num_train_timesteps": 1000, "set_alpha_to_one": False, "steps_offset": 1,
    "timestep_spacing": "leading", "clip_sample": False, "prediction_type": "epsilon",
}
G = torch.Generator().manual_seed(0)


def _sched():
    return diffusers.DDIMScheduler.from_config(SCHED_CFG)


def _rand(*shape):
    return torch.randn(*shape, generator=G)


def test_x0_eps_roundtrip():
    x, eps, a = _rand(1, 4, 8, 8), _rand(1, 4, 8, 8), torch.tensor(0.3)
    x0 = x0_from_eps(x, eps, a)
    assert torch.allclose(eps_from_x0(x, x0, a), eps, atol=1e-5)


def test_projected_step_without_target_matches_diffusers_ddim():
    s = _sched()
    s.set_timesteps(10)
    t = int(s.timesteps[3])
    tp = int(s.timesteps[4])
    x, eps = _rand(1, 4, 8, 8), _rand(1, 4, 8, 8)
    ref = s.step(eps, t, x).prev_sample
    out = projected_step(x, eps, s.alphas_cumprod[t], s.alphas_cumprod[tp], None, 0.0)
    assert torch.allclose(out, ref, atol=1e-5)


def test_projected_step_lands_on_target_x0():
    x, eps = _rand(1, 4, 8, 8), _rand(1, 4, 8, 8)
    a_t, a_p = torch.tensor(0.2), torch.tensor(0.5)
    target = _rand(1, 4, 8, 8)
    out = projected_step(x, eps, a_t, a_p, target, 1.0)
    x0p = target
    eps_p = (x - a_t.sqrt() * x0p) / (1 - a_t).sqrt()
    assert torch.allclose(out, a_p.sqrt() * x0p + (1 - a_p).sqrt() * eps_p, atol=1e-5)
    half = projected_step(x, eps, a_t, a_p, target, 0.5)
    x0_half = 0.5 * x0_from_eps(x, eps, a_t) + 0.5 * target
    assert torch.allclose(x0_from_eps(half, eps_from_x0(x, x0_half, a_t), a_p), x0_half, atol=1e-4)


def test_projection_weight_window():
    spec = ProjectionSpec(start_frac=0.5, stop_frac=1.0, w_start=0.2, w_end=1.0)
    assert projection_weight(spec, 0.4) is None and projection_weight(spec, 1.0) is None
    assert projection_weight(spec, 0.5) == pytest.approx(0.2)
    assert projection_weight(spec, 0.75) == pytest.approx(0.6)


def test_full_projection_converges_to_projector_output_and_blend_holds_base():
    z_base = _rand(1, 4, 8, 8)
    target = torch.zeros(1, 4, 8, 8)
    calls = []

    def projector(z, p):
        calls.append(p)
        return target

    out = constrained_sample(lambda x, t: torch.zeros_like(x), _sched(), z_base, 10, 0.8,
                             torch.Generator().manual_seed(1), projector,
                             ProjectionSpec(0.0, 1.01, 1.0, 1.0), None, ResampleSpec(0, 0.0))
    assert len(calls) == 8 and calls[0] == 0.0 and calls[-1] == 1.0
    # x0 forced to 0 every step: only sqrt(1 - abar_final) * eps' remains (~0.03 * a few sigma)
    assert out.abs().max() < 0.2 and out.abs().mean() < 0.05

    m = torch.zeros(1, 8, 8)
    m[:, :4] = 1
    out2 = constrained_sample(lambda x, t: torch.zeros_like(x), _sched(), z_base, 10, None,
                              torch.Generator().manual_seed(1), None, None,
                              LatentBlend(BlendSpec(1.01, 0.25), m), ResampleSpec(1, 0.5))
    assert torch.allclose(out2[:, :, :4], z_base[:, :, :4])
