"""Render perspective top-down scene layers for trained objects, plus a demo sheet.

Usage (wrap in shadowgen.gpu_guard; gsplat needs the GPU, SD2 is not loaded):
    python scripts/render_scene_layers.py --exp configs/spikes/object_layers.yaml

For every source object and camera height ratio, writes
<outputs>/<output_subdir>/<object>_h<ratio>/ through ``scene.layers.save_layers`` (validated by
reloading), then <sheet_name>: rows = objects, columns = height ratios, each tile = white paper, the
shadow as flat grey, the object composited on top. Appends a manifest row.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.object3d.gaussians import activate, load_checkpoint
from shadowgen.object3d.pose import contact_center, rotate_about_z
from shadowgen.object3d.render import RasterSettings
from shadowgen.object3d.scene_layers import (corner_framing, framing_azimuth, object_diameter, render_scene_layers,
                                             visible_shadow_area, window_extent)
from shadowgen.object3d.shadow import ShadowSettings
from shadowgen.scene.layers import load_layers, save_layers
from shadowgen.scene.types import DirectionalLight


def composite(layers, spec) -> np.ndarray:
    paper = np.asarray(spec["paper_rgb"], dtype=np.float32)
    shadow = (layers.shadow.astype(np.float32) / 255 > float(spec["shadow_threshold"]))[..., None]
    below = np.where(shadow, float(spec["shadow_gray"]) * paper, paper)
    rgba = layers.object_rgba.astype(np.float32) / 255
    out = rgba[..., :3] + (1 - rgba[..., 3:]) * below
    return (out.clip(0, 1) * 255).round().astype(np.uint8)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args(argv))
    ex = cfg.experiment
    t0 = time.monotonic()
    root = cfg.paths.outputs / ex["output_subdir"]
    sheet_spec = ex["sheet"]
    tile_px = int(sheet_spec["tile_px"])
    rows, outputs, records = [], [], []
    for src in ex["sources"]:
        src_dir = cfg.root / src
        params, payload = load_checkpoint(src_dir / "checkpoint.pt", cfg.device)
        spec = payload["config"]["experiment"]
        contact = contact_center(params, float(ex["contact"]["opacity_threshold"]), float(ex["contact"]["band"]))
        diameter = object_diameter(params, float(ex["contact"]["opacity_threshold"]))
        azimuth = framing_azimuth(ex["framing"])
        light = DirectionalLight(azimuth, float(ex["light_elevation_deg"]))
        settings = ShadowSettings.from_spec(spec["export"]["shadow"])
        opaque = torch.sigmoid(params["opacities"]) > float(ex["contact"]["opacity_threshold"])
        top = float(params["means"][opaque, 2].max())
        raster = RasterSettings.from_spec(spec["render"]["raster"])
        g0 = activate(params)
        yaws = [float(y) for y in ex["framing"].get("yaw_degs", [0.0])]
        tiles = []
        for yaw in yaws:
            g = g0 if abs(yaw) < 1e-6 else rotate_about_z(g0, yaw, contact)
            area = visible_shadow_area(g, contact, light, settings, ex["shadow_probe"])
            window = corner_framing(contact, window_extent(ex["framing"], diameter, area), ex["framing"])
            named = len(yaws) > 1 or abs(yaw) >= 1e-6
            for ratio in ex["height_ratios"]:
                height = float(ratio) * window.extent
                source = {"kind": "gaussians", "name": src_dir.name, "checkpoint": f"{src}/checkpoint.pt",
                          "prompt": spec["object"]["prompt"], "contact_xy": list(contact),
                          "height_ratio": float(ratio), "yaw_deg": yaw}
                layers = render_scene_layers(g, window, light, height, settings, raster, source)
                dirname = f"{src_dir.name}_h{ratio:g}" + (f"_y{yaw:g}" if named else "")
                out_dir = save_layers(root / dirname, layers)
                load_layers(out_dir)  # round-trip validation through the shared reader
                outputs.append(str(out_dir))
                alpha = layers.object_rgba[..., 3] / 255
                visible = (layers.shadow / 255 > float(sheet_spec["shadow_threshold"])) & (alpha < 0.5)
                img = Image.fromarray(composite(layers, sheet_spec)).resize((tile_px, tile_px), Image.LANCZOS)
                ImageDraw.Draw(img).text(
                    (4, 4), f"{src_dir.name}  h {ratio:g}  yaw {yaw:g}  shadow {visible.mean():.2f}", fill=(0, 0, 0))
                tiles.append(img)
                records.append({"object": src_dir.name, "height_ratio": float(ratio), "yaw_deg": yaw,
                                "window_extent": window.extent, "camera_height": height, "object_top_z": top,
                                "light_azimuth_deg": azimuth, "object_alpha_frac": float(alpha.mean()),
                                "visible_shadow_frac": float(visible.mean())})
        rows.append(tiles)
    sheet = Image.new("RGB", (tile_px * len(rows[0]) + 2 * (len(rows[0]) - 1), tile_px * len(rows) + 2 * (len(rows) - 1)),
                      (128, 128, 128))
    for r, tiles in enumerate(rows):
        for c, tile in enumerate(tiles):
            sheet.paste(tile, (c * (tile_px + 2), r * (tile_px + 2)))
    sheet.save(root / ex["sheet_name"])
    print(json.dumps(records), flush=True)
    append_record(cfg.paths.manifest, RunRecord(
        stage=ex["stage"], seed=cfg.seed, config=config_to_dict(cfg), outputs=[*outputs, str(root / ex["sheet_name"])],
        metrics={"views": records}, runtime_s=time.monotonic() - t0,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
