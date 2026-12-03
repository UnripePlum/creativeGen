"""What stage 4 is allowed to change: free per-Gaussian motion or a smooth lattice warp.

Contract
--------
``Deformation`` (protocol) exposes
  * ``trainable() -> dict[name, (Parameter, lr)]``: one Adam each;
  * ``geometry() -> (ActivatedGaussians, covariances or None)``: the current, differentiable object;
  * ``regularization() -> (scalar, terms)``: already weighted;
  * ``project_() -> dict``: hard constraints after each step (bounds, caps), returns counters;
  * ``baked() -> ParameterDict``: the current object as plain raw Gaussian parameters (for
    checkpoints, turntables, shadow sheets and families).
``FreeDeformation`` is round 2: every Gaussian parameter is trainable, anchored to the stage-1
values, with ``bounds.suppress_outside``. ``LatticeDeformation`` trains only a
``lattice.Lattice``; opacities and colours are frozen, centres and covariances follow the warp.
``bake_covariances(cov) -> (quats, log_scales)`` inverts R diag(s^2) R^T (``rotation_to_quat``).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol

import torch

from shadowgen.object3d.bounds import suppress_outside
from shadowgen.object3d.gaussians import GAUSSIAN_KEYS, ActivatedGaussians, activate
from shadowgen.object3d.lattice import Lattice
from shadowgen.object3d.shadow_match import anchor_loss


class Deformation(Protocol):
    def trainable(self) -> dict[str, tuple[torch.nn.Parameter, float]]: ...
    def geometry(self) -> tuple[ActivatedGaussians, Optional[torch.Tensor]]: ...
    def regularization(self) -> tuple[torch.Tensor, dict[str, float]]: ...
    def project_(self) -> dict[str, int]: ...
    def baked(self) -> torch.nn.ParameterDict: ...


class FreeDeformation:
    def __init__(self, params: torch.nn.ParameterDict, reference: Mapping[str, torch.Tensor],
                 lrs: Mapping[str, float], anchor: Mapping[str, float], w_reg: float, bounds: Mapping[str, Any]):
        self.params, self.reference, self.lrs = params, reference, lrs
        self.anchor, self.w_reg, self.bounds = anchor, float(w_reg), bounds

    def trainable(self):
        return {k: (self.params[k], float(self.lrs[k])) for k in self.params.keys()}

    def geometry(self):
        return activate(self.params), None

    def regularization(self):
        if self.w_reg <= 0:
            return self.params["means"].new_zeros(()), {}
        reg, terms = anchor_loss(self.params, self.reference, self.anchor)
        return self.w_reg * reg, terms

    def project_(self):
        return {"outside": suppress_outside(self.params, self.bounds)}

    def baked(self):
        return self.params


class LatticeDeformation:
    def __init__(self, base: Mapping[str, torch.Tensor], lattice: Lattice, lr: float, w_smooth: float, w_mag: float):
        self.base = {k: v.detach() for k, v in base.items()}
        self.g0 = activate(self.base)
        self.lattice, self.lr = lattice, float(lr)
        self.w_smooth, self.w_mag = float(w_smooth), float(w_mag)

    def trainable(self):
        return {"lattice": (self.lattice.D, self.lr)}

    def geometry(self):
        return self.lattice.warp_gaussians(self.g0)

    def regularization(self):
        smooth, mag = self.lattice.smoothness(), self.lattice.magnitude()
        terms = {"lattice_smooth": float(smooth.detach()), "lattice_mag": float(mag.detach()),
                 "lattice_max": float(self.lattice.D.detach().norm(dim=-1).max())}
        return self.w_smooth * smooth + self.w_mag * mag, terms

    def project_(self):
        self.lattice.project_()
        return {}

    @torch.no_grad()
    def baked(self):
        g, cov = self.geometry()
        quats, log_scales = bake_covariances(cov)
        raw = dict(self.base) | {"means": g.means, "quats": quats, "scales": log_scales}
        return torch.nn.ParameterDict({k: torch.nn.Parameter(raw[k].detach().clone()) for k in GAUSSIAN_KEYS})


def bake_covariances(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    evals, R = torch.linalg.eigh(cov)
    R = R * torch.where(torch.linalg.det(R) < 0, -1.0, 1.0)[:, None, None]  # proper rotation
    quats = rotation_to_quat(R)
    return quats, 0.5 * evals.clamp_min(1e-12).log()


def rotation_to_quat(m: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) proper rotations -> (N, 4) unit wxyz, using the numerically largest branch (Shepperd)."""
    m00, m11, m22 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    cands = []
    for k, diag in enumerate((1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22)):
        r = 0.5 * diag.clamp_min(1e-12).sqrt()
        f = 0.25 / r
        if k == 0:
            q = (r, (m[:, 2, 1] - m[:, 1, 2]) * f, (m[:, 0, 2] - m[:, 2, 0]) * f, (m[:, 1, 0] - m[:, 0, 1]) * f)
        elif k == 1:
            q = ((m[:, 2, 1] - m[:, 1, 2]) * f, r, (m[:, 0, 1] + m[:, 1, 0]) * f, (m[:, 0, 2] + m[:, 2, 0]) * f)
        elif k == 2:
            q = ((m[:, 0, 2] - m[:, 2, 0]) * f, (m[:, 0, 1] + m[:, 1, 0]) * f, r, (m[:, 1, 2] + m[:, 2, 1]) * f)
        else:
            q = ((m[:, 1, 0] - m[:, 0, 1]) * f, (m[:, 0, 2] + m[:, 2, 0]) * f, (m[:, 1, 2] + m[:, 2, 1]) * f, r)
        cands.append(torch.stack(q, -1))
    choice = torch.stack([1 + m00 + m11 + m22, m00, m11, m22], -1).argmax(-1)
    q = torch.stack(cands, 1)[torch.arange(len(m)), choice]
    return torch.nn.functional.normalize(q, dim=-1)
