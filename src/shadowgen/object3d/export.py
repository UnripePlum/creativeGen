"""Per-object deliverables: turntable grid and video, top-down view, shadow contact sheet, index.

Contract
--------
Every function takes activated Gaussians plus the relevant YAML sub-spec and writes one file,
returning its path (and, for the contact sheet, one record per light).
  * ``write_turntable_grid``  : ``n_views`` orbit views on the background colour, ``make_grid``.
  * ``write_turntable_video`` : 360-degree orbit, mp4 via imageio-ffmpeg.
  * ``write_topdown``         : ``object_rgb`` composited on the paper colour.
  * ``write_shadow_sheet``    : for each (elevation, azimuth) a tile = paper darkened by the cast
    shadow with the object's top view on top, labelled with the box-counting fractal dimension of
    the binarised shadow's contour.
  * ``write_index_html``      : links the files above and tabulates the metrics.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.utils import make_grid

from shadowgen.object3d.cameras import turntable_cameras
from shadowgen.object3d.fractal import box_counting_dimension, contour
from shadowgen.object3d.gaussians import ActivatedGaussians
from shadowgen.object3d.render import RasterSettings, render
from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers


def _to_uint8(chw: torch.Tensor) -> np.ndarray:
    return (chw.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy() * 255).round().astype(np.uint8)


def canvas_from_spec(spec: Mapping[str, Any]) -> PaperCanvas:
    return PaperCanvas(int(spec["size_px"]), float(spec["extent"]), tuple(float(v) for v in spec["center_xy"]))


@torch.no_grad()
def orbit_frames(g: ActivatedGaussians, spec: Mapping[str, Any], raster: RasterSettings, n: int) -> list[torch.Tensor]:
    cams = turntable_cameras(spec, n, int(spec["size"]))
    bg = torch.tensor(spec["background"], dtype=torch.float32, device=g.means.device)
    frames = []
    for i in range(n):  # one camera at a time keeps memory flat
        one = type(cams)(cams.viewmats[i:i + 1], cams.Ks[i:i + 1], cams.width, cams.height, cams.model,
                         cams.azimuth_deg[i:i + 1], cams.elevation_deg[i:i + 1])
        frames.append(render(g, one, raster, backgrounds=bg[None]).rgb[0].permute(2, 0, 1))
    return frames


def write_turntable_grid(g: ActivatedGaussians, spec: Mapping[str, Any], raster: RasterSettings, path: Path) -> Path:
    frames = orbit_frames(g, spec, raster, int(spec["grid_views"]))
    grid = make_grid(torch.stack(frames), nrow=int(spec["grid_nrow"]), padding=2, pad_value=1.0)
    Image.fromarray(_to_uint8(grid)).save(path)
    return path


def write_turntable_video(g: ActivatedGaussians, spec: Mapping[str, Any], raster: RasterSettings, path: Path) -> Path:
    frames = orbit_frames(g, spec, raster, int(spec["video_frames"]))
    imageio.mimwrite(path, [_to_uint8(f) for f in frames], fps=int(spec["video_fps"]), codec="libx264")
    return path


def composite_on_paper(layers: ShadowLayers, paper_rgb: Sequence[float], darkness: float) -> torch.Tensor:
    paper = torch.tensor(paper_rgb, dtype=torch.float32, device=layers.shadow.device).view(3, 1, 1)
    shaded = paper * (1 - darkness * layers.shadow)
    obj = layers.object_rgb if layers.object_rgb is not None else torch.zeros_like(shaded)
    return obj + (1 - layers.footprint) * shaded


@torch.no_grad()
def write_topdown(g: ActivatedGaussians, spec: Mapping[str, Any], settings: ShadowSettings, path: Path) -> Path:
    canvas = canvas_from_spec(spec["canvas"])
    overhead = DirectionalLight(0.0, 90.0)  # shadow hidden under the object
    layers = render_shadow_layers(g, overhead, canvas, settings)
    Image.fromarray(_to_uint8(composite_on_paper(layers, spec["paper_rgb"], 0.0))).save(path)
    return path


def _label(tile: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(tile)
    ImageDraw.Draw(img).text((4, 4), text, fill=(0, 0, 0))
    return np.asarray(img)


@torch.no_grad()
def write_shadow_sheet(g: ActivatedGaussians, spec: Mapping[str, Any], settings: ShadowSettings,
                       path: Path) -> tuple[Path, list[dict[str, float]]]:
    """Rows = elevations, columns = azimuths."""
    canvas = canvas_from_spec(spec["canvas"])
    n_az = int(spec["n_azimuths"])
    fd_spec = spec["fractal"]
    tiles, records = [], []
    for el in spec["elevations_deg"]:
        for k in range(n_az):
            light = DirectionalLight(360.0 * k / n_az, float(el))
            layers = render_shadow_layers(g, light, canvas, settings)
            mask = layers.shadow[0] > float(fd_spec["threshold"])
            fd = box_counting_dimension(contour(mask), fd_spec["box_sizes"])
            records.append({"azimuth_deg": light.azimuth_deg, "elevation_deg": light.elevation_deg,
                            "fractal_dimension": fd, "shadow_area_frac": float(mask.float().mean())})
            tile = _to_uint8(composite_on_paper(layers, spec["paper_rgb"], float(spec["darkness"])))
            tiles.append(torch.from_numpy(_label(tile, f"az{light.azimuth_deg:.0f} el{el:g} FD{fd:.3f}")).permute(2, 0, 1))
    grid = make_grid(torch.stack(tiles).float() / 255, nrow=n_az, padding=2, pad_value=0.5)
    Image.fromarray(_to_uint8(grid)).save(path)
    return path, records


def write_index_html(path: Path, title: str, files: Mapping[str, str], metrics: Mapping[str, Any],
                     shadow_records: Sequence[Mapping[str, float]]) -> Path:
    """``files`` maps a caption to a path relative to ``path.parent``."""
    parts = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>",
             "<style>body{font-family:sans-serif;margin:16px;background:#fff;color:#111}"
             "img,video{max-width:100%;border:1px solid #ccc}td,th{padding:2px 8px;text-align:right}</style>",
             f"<h1>{html.escape(title)}</h1>",
             f"<pre>{html.escape(json.dumps(metrics, indent=2, ensure_ascii=False))}</pre>"]
    for caption, rel in files.items():
        tag = (f"<video src='{html.escape(rel)}' controls loop></video>" if rel.endswith(".mp4")
               else f"<a href='{html.escape(rel)}'>{html.escape(rel)}</a>" if not rel.endswith(".png")
               else f"<img src='{html.escape(rel)}'>")
        parts.append(f"<h2>{html.escape(caption)}</h2>{tag}")
    parts.append("<h2>Shadow fractal dimensions</h2><table><tr><th>elevation</th><th>azimuth</th>"
                 "<th>FD</th><th>area</th></tr>")
    parts += [f"<tr><td>{r['elevation_deg']:g}</td><td>{r['azimuth_deg']:g}</td>"
              f"<td>{r['fractal_dimension']:.3f}</td><td>{r['shadow_area_frac']:.4f}</td></tr>" for r in shadow_records]
    parts.append("</table>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
