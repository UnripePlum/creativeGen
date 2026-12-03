"""Lattice warp, covariance baking and the floater measure (CPU only)."""

import math

import pytest
import torch

from shadowgen.object3d.deformation import LatticeDeformation, bake_covariances, rotation_to_quat
from shadowgen.object3d.floaters import floater_stats, main_component
from shadowgen.object3d.gaussians import ActivatedGaussians, activate
from shadowgen.object3d.lattice import Lattice, LatticeBox
from shadowgen.object3d.shadow import covariances

BOX = LatticeBox((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0))


def _gaussians(n=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.rand(n, 3, generator=g) * torch.tensor([1.6, 1.6, 0.8]) + torch.tensor([-0.8, -0.8, 0.1])
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    scales = 0.01 + 0.05 * torch.rand(n, 3, generator=g)
    return ActivatedGaussians(means, quats, scales, torch.full((n,), 0.9), torch.rand(n, 3, generator=g))


def test_identity_lattice_changes_nothing():
    g = _gaussians()
    lat = Lattice(BOX, (5, 4, 3), 0.5, True, "cpu")
    moved, cov = lat.warp_gaussians(g)
    assert torch.equal(moved.means, g.means)
    assert torch.allclose(cov, covariances(g), atol=1e-7)
    assert float(lat.smoothness()) == 0.0 and float(lat.magnitude()) == 0.0


def test_uniform_stretch_moves_centres_and_covariances():
    s = 1.3
    g = _gaussians()
    lat = Lattice(BOX, (6, 5, 4), 10.0, False, "cpu")
    nz, ny, nx = lat.D.shape[:3]
    x_nodes = torch.linspace(BOX.lo[0], BOX.hi[0], nx)
    with torch.no_grad():
        lat.D[..., 0] = ((s - 1) * (x_nodes - BOX.lo[0])).view(1, 1, nx)  # x -> lo + s (x - lo)
    moved, cov = lat.warp_gaussians(g)
    expected = g.means.clone()
    expected[:, 0] = BOX.lo[0] + s * (g.means[:, 0] - BOX.lo[0])
    assert torch.allclose(moved.means, expected, atol=1e-5)
    J = torch.diag(torch.tensor([s, 1.0, 1.0]))
    assert torch.allclose(cov, J @ covariances(g) @ J.T, atol=1e-6)
    assert float(lat.smoothness()) == pytest.approx(0.0, abs=1e-10)  # affine fields cost no smoothness


def test_project_caps_displacement_and_pins_floor():
    lat = Lattice(BOX, (3, 3, 3), 0.2, True, "cpu")
    with torch.no_grad():
        lat.D.fill_(1.0)
    lat.project_()
    assert torch.allclose(lat.D.norm(dim=-1)[1:], torch.full((2, 3, 3), 0.2))
    assert float(lat.D[0].abs().max()) == 0.0


def test_baked_parameters_reproduce_warped_covariances():
    g = _gaussians(seed=1)
    raw = {"means": g.means, "quats": g.quats, "scales": g.scales.log(),
           "opacities": torch.logit(g.opacities), "colors": torch.logit(g.colors)}
    lat = Lattice(BOX, (4, 4, 4), 1.0, True, "cpu")
    with torch.no_grad():
        lat.D.normal_(0.0, 0.05, generator=torch.Generator().manual_seed(2))
    deform = LatticeDeformation(raw, lat, 1e-3, 1.0, 1.0)
    warped, cov = deform.geometry()
    baked = activate(deform.baked())
    assert torch.allclose(baked.means, warped.means, atol=1e-6)
    assert torch.allclose(covariances(baked), cov, atol=1e-6)
    assert torch.allclose(baked.opacities, g.opacities) and torch.allclose(baked.colors, g.colors)


def test_rotation_to_quat_handles_half_turns():
    R = torch.diag(torch.tensor([1.0, -1.0, -1.0]))[None]  # 180 degrees about x
    q = rotation_to_quat(R)
    assert torch.allclose(q.abs(), torch.tensor([[0.0, 1.0, 0.0, 0.0]]), atol=1e-6)


def test_floater_stats_counts_detached_blob_including_translucent_clouds():
    g = torch.Generator().manual_seed(0)
    body = torch.rand(900, 3, generator=g) * 0.5
    cloud = torch.rand(100, 3, generator=g) * 0.08 + 1.0  # many faint Gaussians that add up to a solid blob
    means, opac = torch.cat([body, cloud]), torch.cat([torch.ones(900), torch.full((100,), 0.2)])
    stats = floater_stats(means, opac, 0.5, 0.05)
    assert stats["n_components"] == 2 and 0.0 < stats["floater_frac"] < 0.05
    main, n = main_component(means, opac, 0.5, 0.05)
    assert n == 2 and bool(main[:900].all()) and not bool(main[900:].any())
    assert floater_stats(body, torch.ones(900), 0.5, 0.05)["floater_frac"] == 0.0
    assert math.isnan(floater_stats(body, torch.zeros(900), 0.5, 0.05)["floater_frac"])
