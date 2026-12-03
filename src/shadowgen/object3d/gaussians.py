"""3D Gaussian parameter set: storage convention, activation, primitive init, checkpoints.

Contract
--------
Parameters live in a ``torch.nn.ParameterDict`` whose keys and raw spaces follow gsplat's
strategy convention:
    means     (N, 3)  world coordinates (z up, paper at z = 0)
    scales    (N, 3)  log of the per-axis standard deviation
    quats     (N, 4)  wxyz, not necessarily normalised
    opacities (N,)    logit of opacity
    colors    (N, 3)  logit of RGB (sigmoid gives [0, 1])
``activate(params)`` returns the rendering-space values. ``init_ellipsoid(spec, ...)`` samples
points uniformly inside an ellipsoid resting on z = 0 (a code-generated primitive, no asset).
``init_box_fill(spec, device)`` puts one isotropic Gaussian on every grid centre inside each
axis-aligned box (a code-generated primitive, no asset). Checkpoints store raw parameters plus
a JSON-serialisable payload (config snapshot, metadata).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from shadowgen.scene.primitives import build_solid, sample_points

GAUSSIAN_KEYS = ("means", "scales", "quats", "opacities", "colors")


@dataclass(frozen=True)
class ActivatedGaussians:
    means: torch.Tensor      # (N, 3)
    quats: torch.Tensor      # (N, 4) unit wxyz
    scales: torch.Tensor     # (N, 3) standard deviations
    opacities: torch.Tensor  # (N,) in (0, 1)
    colors: torch.Tensor     # (N, 3) in (0, 1)


def activate(params: Mapping[str, torch.Tensor]) -> ActivatedGaussians:
    return ActivatedGaussians(
        means=params["means"],
        quats=torch.nn.functional.normalize(params["quats"], dim=-1),
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=torch.sigmoid(params["colors"]),
    )


def init_ellipsoid(spec: Mapping[str, Any], generator: torch.Generator, device: str) -> torch.nn.ParameterDict:
    """Uniform samples inside an ellipsoid whose lowest point touches z = 0.

    ``spec`` keys: num_points, radii [rx, ry, rz], center_xy [x, y], scale (world std),
    opacity, color [r, g, b], color_jitter.
    """
    n = int(spec["num_points"])
    radii = torch.tensor(spec["radii"], dtype=torch.float32)
    center = torch.tensor([*spec["center_xy"], float(spec["radii"][2])], dtype=torch.float32)
    direction = torch.nn.functional.normalize(torch.randn(n, 3, generator=generator), dim=-1)
    radius = torch.rand(n, 1, generator=generator).pow(1.0 / 3.0)
    means = center + direction * radius * radii

    color = torch.tensor(spec["color"], dtype=torch.float32).expand(n, 3)
    color = color + float(spec["color_jitter"]) * torch.randn(n, 3, generator=generator)
    color = color.clamp(1e-3, 1 - 1e-3)
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0

    raw = {
        "means": means,
        "scales": torch.full((n, 3), float(spec["scale"])).log(),
        "quats": quats,
        "opacities": torch.logit(torch.full((n,), float(spec["opacity"]))),
        "colors": torch.logit(color),
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(raw[k].to(device)) for k in GAUSSIAN_KEYS})


def init_box_fill(spec: Mapping[str, Any], device: str) -> torch.nn.ParameterDict:
    """One isotropic Gaussian at each grid centre inside each axis-aligned box.

    ``spec`` keys: ``spacing`` (world pitch), ``scale_frac`` (std = spacing * scale_frac),
    ``opacity`` in (0, 1), ``parts``: a sequence of ``{origin, size, color}``. ``color`` is
    three channels in (0, 1). Overlapping boxes keep a Gaussian from each part. An empty part
    list, a box that holds no samples, or a color outside (0, 1) raises ``ValueError``.
    """
    spacing = float(spec["spacing"])
    scale = spacing * float(spec["scale_frac"])
    opacity = float(spec["opacity"])
    parts: Sequence[Mapping[str, Any]] = spec["parts"]
    if spacing <= 0 or scale <= 0 or not 0.0 < opacity < 1.0:
        raise ValueError("spacing and scale_frac must be > 0 and opacity must lie in (0, 1)")
    if len(parts) == 0:
        raise ValueError("box fill parts is empty")

    means: list[torch.Tensor] = []
    colors: list[torch.Tensor] = []
    for part in parts:
        pts = sample_points(build_solid({"kind": "box", "origin": part["origin"], "size": part["size"]}), spacing)
        if pts.shape[0] == 0:
            raise ValueError(f"box origin {part['origin']} size {part['size']} is empty at spacing {spacing}")
        color = torch.tensor([float(v) for v in part["color"]], dtype=torch.float32)
        if color.shape != (3,) or not bool(((color > 0) & (color < 1)).all()):
            raise ValueError(f"color must be three values in (0, 1), got {part['color']}")
        means.append(pts)
        colors.append(color.expand(pts.shape[0], 3).clone())

    means_t = torch.cat(means, dim=0)
    n = means_t.shape[0]
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    raw = {
        "means": means_t,
        "scales": torch.full((n, 3), scale).log(),
        "quats": quats,
        "opacities": torch.logit(torch.full((n,), opacity)),
        "colors": torch.logit(torch.cat(colors, dim=0)),
    }
    return torch.nn.ParameterDict({k: torch.nn.Parameter(raw[k].to(device)) for k in GAUSSIAN_KEYS})


def save_checkpoint(path: Path, params: Mapping[str, torch.Tensor], payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: params[k].detach().cpu().clone() for k in GAUSSIAN_KEYS}
    torch.save({"params": tensors, "payload": dict(payload)}, path)


def load_checkpoint(path: Path, device: str) -> tuple[torch.nn.ParameterDict, dict[str, Any]]:
    blob = torch.load(path, map_location=device, weights_only=False)
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v.to(device)) for k, v in blob["params"].items()})
    return params, blob["payload"]
