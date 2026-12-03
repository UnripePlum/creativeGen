"""Fill ``scene.layers.SceneLayers`` for a Gaussian object: perspective top-down object + paper shadow.

Contract
--------
``perspective_topdown_camera(window, height) -> CameraBatch``: pinhole at ``height`` above the
window centre, looking down (-z), focal = image_px * height / extent, so z = 0 maps exactly onto
the shared paper raster (``topdown_ortho_camera`` does the same for an orthographic view).
``light_azimuth_for(placement)``: the light comes from the object's corner side, so the shadow
runs from the object towards the window centre. ``framing_azimuth(framing)`` uses an explicit
``light_azimuth_deg`` when the profile must stay upright on the page.
``visible_shadow_area(g, contact_xy, light, settings, probe)``: paper area (world units^2) of the
cast shadow not covered by the object's own footprint, from a large orthographic probe canvas.
``window_extent(spec, diameter, shadow_area)``: the window side; ``spec["mode"]`` is
``size_fraction`` (side = diameter / size_fraction) or ``shadow_fraction`` (side chosen so the
visible shadow covers ``target_shadow_frac`` of the window: sqrt(area / target)).
``corner_framing(contact_xy, extent, spec) -> window``: the contact point sits at ``placement``
(fractions of the side, relative to the window centre).
``render_scene_layers(g, window, light, height, settings, raster, source) -> SceneLayers``.
``object_diameter(params, opacity_threshold)``: largest xy extent of the opaque Gaussians.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch

from shadowgen.object3d.cameras import CameraBatch, perspective_topdown_camera, topdown_ortho_camera
from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.render import RasterSettings, render
from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
from shadowgen.scene.layers import SceneLayers
from shadowgen.scene.types import DirectionalLight, PaperCanvas


@torch.no_grad()
def object_diameter(params: Mapping[str, torch.Tensor], opacity_threshold: float) -> float:
    xy = params["means"][torch.sigmoid(params["opacities"]) > opacity_threshold, :2]
    return float((xy.max(0).values - xy.min(0).values).max())


def light_azimuth_for(placement: Sequence[float]) -> float:
    return math.degrees(math.atan2(float(placement[1]), float(placement[0])))


def framing_azimuth(framing: Mapping[str, Any]) -> float:
    """Light azimuth in degrees. An explicit ``light_azimuth_deg`` wins; otherwise the light
    comes from the object's side of the window so the shadow falls toward the centre."""
    if "light_azimuth_deg" in framing:
        return float(framing["light_azimuth_deg"])
    return light_azimuth_for(framing["placement"])


@torch.no_grad()
def visible_shadow_area(g: ActivatedGaussians, contact_xy: Sequence[float], light: DirectionalLight,
                        settings: ShadowSettings, probe: Mapping[str, Any]) -> float:
    canvas = PaperCanvas(int(probe["size_px"]), float(probe["extent"]), (float(contact_xy[0]), float(contact_xy[1])))
    layers = render_shadow_layers(g, light, canvas, settings)
    pixel_area = (canvas.extent / canvas.size_px) ** 2
    return float((layers.shadow * (1 - layers.footprint)).sum()) * pixel_area


def window_extent(spec: Mapping[str, Any], diameter: float, shadow_area: float) -> float:
    if spec["mode"] == "size_fraction":
        return diameter / float(spec["size_fraction"])
    if spec["mode"] == "shadow_fraction":
        return math.sqrt(shadow_area / float(spec["target_shadow_frac"]))
    raise ValueError(f"unknown framing mode {spec['mode']!r}")


def corner_framing(contact_xy: Sequence[float], extent: float, spec: Mapping[str, Any]) -> PaperCanvas:
    px, py = (float(v) for v in spec["placement"])
    center = (float(contact_xy[0]) - px * extent, float(contact_xy[1]) - py * extent)
    return PaperCanvas(int(spec["image_px"]), extent, center)


def _u8(x: torch.Tensor):
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


@torch.no_grad()
def render_scene_layers(g: ActivatedGaussians, window: PaperCanvas, light: DirectionalLight, height: float,
                        settings: ShadowSettings, raster: RasterSettings, source: Mapping[str, Any]) -> SceneLayers:
    out = render(g, perspective_topdown_camera(window, height), raster)  # black background = premultiplied
    alpha = out.alpha[0].clamp(0, 1)
    rgb = torch.minimum(out.rgb[0].clamp(0, 1), alpha)
    shadow = render_shadow_layers(g, light, window, settings).shadow[0]
    return SceneLayers(
        image_px=window.size_px, window_center_xy=window.center_xy, window_extent=window.extent,
        camera_height=float(height), light_azimuth_deg=light.azimuth_deg, light_elevation_deg=light.elevation_deg,
        source=dict(source), object_rgba=_u8(torch.cat([rgb, alpha], dim=-1)), shadow=_u8(shadow),
    )
