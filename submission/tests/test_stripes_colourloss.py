import numpy as np
import torch

from shadowgen.stripes.colourloss import ColourLossSpec, stray
from shadowgen.stripes.wavebands import FAMILIES, constrain, violation_map


def test_stray_is_zero_inside_every_family_and_matches_the_violation_map():
    rng = np.random.default_rng(0)
    rgb = rng.random((3, 8, 8)).astype(np.float32)
    for family in range(len(FAMILIES)):
        inside = constrain(rgb, family)
        fams = torch.tensor([family, family])
        got = stray(torch.from_numpy(np.stack([inside, rgb])), fams)
        assert float(got[0].max()) < 1e-6
        assert np.array_equal((got[1] > 0).numpy(), violation_map(rgb, family, 0.0))


def test_stray_has_a_gradient_that_lowers_it():
    img = torch.full((1, 3, 4, 4), 0.2, requires_grad=True)
    with torch.no_grad():
        img[0, 0] = 0.9                                    # red above the others: outside the red-free family
    loss = stray(img, torch.tensor([0])).mean()
    loss.backward()
    assert float(loss) > 0 and float(img.grad[0, 0].mean()) > 0


def test_spec_from_mapping():
    assert ColourLossSpec.from_mapping({"t_max": 400, "weight": 2, "crop": 32}) == ColourLossSpec(400, 2.0, 32)
