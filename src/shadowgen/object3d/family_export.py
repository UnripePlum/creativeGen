"""Render a Gaussian object's shadow family in the ``shadowgen.scene.family`` format.

Contract
--------
``family_grid(spec) -> list[(elevation_deg, yaw_deg)]``: elevations ``linspace(start, stop,
count)`` (outer loop) x yaws ``k * 360 / count`` (inner loop).
``render_family(g, contact_xy, spec, settings, source) -> ShadowFamily``: for each entry the
object is turned by ``yaw`` about the vertical line through its ground-contact point, lit from
``light_azimuth_deg`` (the canonical 180 makes the shadow fall towards +x, image right), and
rasterised top-down on a canvas centred on the contact point (``shadow.render_shadow_layers``,
whose raster convention puts world +x right and +y up). The file format itself lives only in
``scene.family``; this module only fills it.
``spec`` keys: canvas_px, extent, light_azimuth_deg, elevations.{start, stop, count}, yaws.count.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.pose import rotate_about_z
from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
from shadowgen.scene.family import FamilyEntry, ShadowFamily
from shadowgen.scene.types import DirectionalLight, PaperCanvas


def family_grid(spec: Mapping[str, Any]) -> list[tuple[float, float]]:
    el = spec["elevations"]
    elevations = np.linspace(float(el["start"]), float(el["stop"]), int(el["count"])).tolist()
    n_yaw = int(spec["yaws"]["count"])
    return [(float(e), 360.0 * k / n_yaw) for e in elevations for k in range(n_yaw)]


def _u8(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


@torch.no_grad()
def render_family(g: ActivatedGaussians, contact_xy: Sequence[float], spec: Mapping[str, Any],
                  settings: ShadowSettings, source: Mapping[str, Any]) -> ShadowFamily:
    canvas = PaperCanvas(int(spec["canvas_px"]), float(spec["extent"]), (float(contact_xy[0]), float(contact_xy[1])))
    grid = family_grid(spec)
    shadow, footprint, rgb = [], [], []
    for elevation, yaw in grid:
        posed = rotate_about_z(g, yaw, contact_xy)
        layers = render_shadow_layers(posed, DirectionalLight(float(spec["light_azimuth_deg"]), elevation),
                                      canvas, settings)
        shadow.append(_u8(layers.shadow[0]))
        footprint.append(_u8(layers.footprint[0]))
        rgb.append(_u8(layers.object_rgb.permute(1, 2, 0)))
    return ShadowFamily(
        canvas_px=canvas.size_px,
        px_per_world=canvas.size_px / canvas.extent,
        source=dict(source),
        entries=tuple(FamilyEntry(i, e, y) for i, (e, y) in enumerate(grid)),
        shadow=np.stack(shadow), footprint=np.stack(footprint), object_rgb=np.stack(rgb),
    )
