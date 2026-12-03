"""Shadow-target loss, procedural targets and yaw pose (CPU only)."""

import math

import pytest
import torch

from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.pose import rotate_about_z
from shadowgen.object3d.shadow import covariances
from shadowgen.object3d.shadow_match import anchor_loss, hard_iou, soft_iou_loss
from shadowgen.object3d.targets import paper_grid, target_mask
from shadowgen.scene.types import DirectionalLight, PaperCanvas

CANVAS = PaperCanvas(size_px=64, extent=4.0, center_xy=(0.5, -0.5))
LIGHT = DirectionalLight(azimuth_deg=180.0, elevation_deg=30.0)  # shadow falls towards +x


def _disc(cx, cy, r, tau=0.05):
    xx, yy = paper_grid(CANVAS, "cpu")
    return torch.sigmoid((r - ((xx - cx) ** 2 + (yy - cy) ** 2).sqrt()) / tau)[None]


def test_soft_iou_limits_and_hard_iou():
    a = (_disc(0.5, -0.5, 0.8) > 0.5).float()
    b = (_disc(1.9, -0.5, 0.3) > 0.5).float()
    assert float(soft_iou_loss(a, a)) == pytest.approx(0.0, abs=1e-5)
    assert float(soft_iou_loss(a, b)) == pytest.approx(1.0, abs=1e-5)
    assert hard_iou(a, a, 0.5) == pytest.approx(1.0)
    assert hard_iou(a, b, 0.5) == 0.0


def test_soft_iou_gradient_moves_a_soft_disc_onto_the_target():
    target = (_disc(1.0, 0.0, 0.6) > 0.5).float()
    center = torch.tensor([0.2, -0.6], requires_grad=True)
    opt = torch.optim.Adam([center], lr=0.02)
    for _ in range(300):
        opt.zero_grad()
        soft_iou_loss(_disc(center[0], center[1], 0.6), target).backward()
        opt.step()
    assert torch.allclose(center.detach(), torch.tensor([1.0, 0.0]), atol=0.05)
    assert hard_iou(_disc(*center.detach().tolist(), 0.6), target, 0.5) > 0.9


def test_anchor_loss_is_zero_at_reference_and_needs_same_count():
    ref = {"means": torch.randn(10, 3), "scales": torch.randn(10, 3), "opacities": torch.randn(10)}
    w = {"means": 1.0, "scales": 0.1, "opacities": 0.1}
    total, _ = anchor_loss(ref, ref, w)
    assert float(total) == 0.0
    moved = dict(ref, means=ref["means"] + torch.tensor([0.1, 0.0, 0.0]))
    assert float(anchor_loss(moved, ref, w)[0]) == pytest.approx(0.01, rel=1e-4)
    with pytest.raises(ValueError):
        anchor_loss({k: v[:5] for k, v in ref.items()}, ref, w)


def _centroid(mask):
    xx, yy = paper_grid(CANVAS, "cpu")
    m = mask[0]
    return float((xx * m).sum() / m.sum()), float((yy * m).sum() / m.sum())


def test_targets_current_warped_and_ellipses():
    contact = (0.5, -0.5)
    current = _disc(1.0, -0.5, 0.4)  # a shadow lying along +u from the contact point
    t0 = target_mask({"kind": "current", "threshold": 0.5}, CANVAS, LIGHT, current, contact)
    assert torch.equal(t0, (current > 0.5).float())

    t1 = target_mask({"kind": "warped_current", "threshold": 0.5, "along": 2.0, "across": 0.5, "pivot": "contact"},
                     CANVAS, LIGHT, current, contact)
    cx, cy = _centroid(t1)
    assert cx == pytest.approx(0.5 + 2 * 0.5, abs=0.07) and cy == pytest.approx(-0.5, abs=0.07)
    assert float(t1.sum()) == pytest.approx(float(t0.sum()), rel=0.15)  # area x 2 x 0.5
    rear = target_mask({"kind": "warped_current", "threshold": 0.5, "along": 2.0, "across": 0.5, "pivot": "rear"},
                       CANVAS, LIGHT, current, contact)
    assert _centroid(rear)[0] == pytest.approx(0.5 + 0.1 + 2 * 0.4, abs=0.07)  # rear edge u=0.1 stays put

    spec = {"kind": "ellipses", "items": [{"center_uv": [1.0, 0.5], "axes": [0.4, 0.2], "angle_deg": 0}]}
    t2 = target_mask(spec, CANVAS, LIGHT, current, contact)
    cx, cy = _centroid(t2)
    assert cx == pytest.approx(1.5, abs=0.05) and cy == pytest.approx(0.0, abs=0.05)  # +v is world +y here
    assert float(t2.sum()) * (4.0 / 64) ** 2 == pytest.approx(math.pi * 0.4 * 0.2, rel=0.1)


def test_rotate_about_z_turns_counter_clockwise_and_rotates_covariances():
    q = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    g = ActivatedGaussians(means=torch.tensor([[2.0, 1.0, 0.3], [1.0, 2.0, 0.0], [1.0, 1.0, 1.0]]), quats=q,
                           scales=torch.tensor([[0.3, 0.1, 0.05]]).expand(3, 3), opacities=torch.ones(3),
                           colors=torch.zeros(3, 3))
    r = rotate_about_z(g, 90.0, (1.0, 1.0))
    assert torch.allclose(r.means, torch.tensor([[1.0, 2.0, 0.3], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]), atol=1e-6)
    Rz = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert torch.allclose(covariances(r), Rz @ covariances(g) @ Rz.T, atol=1e-6)
