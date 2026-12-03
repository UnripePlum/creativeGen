"""Floater measure that applies to any Gaussian object, whatever produced it.

Contract
--------
``main_component(means, opacities, density_threshold, voxel) -> (bool mask (N,), n_components)``:
every Gaussian adds its opacity to the voxel (side ``voxel``) containing its centre; voxels whose
accumulated opacity reaches ``density_threshold`` are solid, joined by 26-connectivity. A
Gaussian belongs to the main piece if its voxel is in the largest component (by opacity mass).
Accumulating matters: SDS often builds a visible blob from many semi-transparent Gaussians.
``floater_stats(...) -> dict``: ``n_components`` and ``floater_frac``, the opacity-mass share
outside the main piece. Mass understates floaters (a blob of a few hundred faint Gaussians next
to a 25k-Gaussian cup is ~0.1% of the mass but clearly visible), so the reported measure is
``floater_area_frac(g, main, cams, raster, alpha_threshold)``: over the given views, the share of
the object's silhouette (alpha >= threshold) that disappears when only the main piece is rendered.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from shadowgen.object3d.cameras import CameraBatch
from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.render import RasterSettings, render


@torch.no_grad()
def label_components(occupied: torch.Tensor) -> torch.Tensor:
    """(D, H, W) bool -> int64 labels (0 = empty), 26-connected, by max-label propagation."""
    labels = torch.zeros(occupied.shape, dtype=torch.float32, device=occupied.device)
    labels[occupied] = torch.arange(1, int(occupied.sum()) + 1, dtype=torch.float32, device=occupied.device)
    while True:
        grown = F.max_pool3d(labels[None, None], 3, stride=1, padding=1)[0, 0] * occupied
        if torch.equal(grown, labels):
            return labels.long()
        labels = grown


@torch.no_grad()
def _voxel_components(means: torch.Tensor, opacities: torch.Tensor, density_threshold: float, voxel: float):
    idx = ((means - means.min(0).values) / voxel).floor().long()
    shape = tuple((idx.max(0).values + 1).tolist())
    density = torch.zeros(shape, dtype=torch.float32, device=means.device)
    density.index_put_((idx[:, 0], idx[:, 1], idx[:, 2]), opacities.float(), accumulate=True)
    solid = density >= density_threshold
    labels = label_components(solid)
    mass = torch.bincount(labels[solid], weights=density[solid], minlength=1)
    return idx, labels, mass


@torch.no_grad()
def main_component(means: torch.Tensor, opacities: torch.Tensor, density_threshold: float,
                   voxel: float) -> tuple[torch.Tensor, int]:
    idx, labels, mass = _voxel_components(means, opacities, density_threshold, voxel)
    if len(mass) < 2:
        return torch.zeros(len(means), dtype=torch.bool, device=means.device), 0
    main = int(mass[1:].argmax()) + 1
    return labels[idx[:, 0], idx[:, 1], idx[:, 2]] == main, int((mass[1:] > 0).sum())


@torch.no_grad()
def floater_stats(means: torch.Tensor, opacities: torch.Tensor, density_threshold: float, voxel: float) -> dict:
    idx, labels, mass = _voxel_components(means, opacities, density_threshold, voxel)
    if len(mass) < 2:
        return {"n_components": 0, "floater_frac": float("nan")}
    return {"n_components": int((mass[1:] > 0).sum()), "floater_frac": float(1.0 - mass[1:].max() / mass[1:].sum())}


@torch.no_grad()
def floater_area_frac(g: ActivatedGaussians, main: torch.Tensor, cams: CameraBatch, raster: RasterSettings,
                      alpha_threshold: float) -> float:
    full = render(g, cams, raster).alpha >= alpha_threshold
    kept = ActivatedGaussians(g.means[main], g.quats[main], g.scales[main], g.opacities[main], g.colors[main])
    core = render(kept, cams, raster).alpha >= alpha_threshold
    return float((full & ~core).sum() / full.sum().clamp_min(1))
