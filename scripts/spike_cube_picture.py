"""Minecraft picture: hard cubes on the paper, the cast shadow, one square eye.

Usage:
  python scripts/spike_cube_picture.py --exp configs/spikes/drawing_minecraft.yaml

The box list is read from ``experiment.boxes`` so the picture and the checkpoint
share one shape. The camera, yaw and contact come from the rendered layers.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from omegaconf import OmegaConf

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.drawing.marks import SquareOnShadow, place_square
from shadowgen.drawing.place import paper_composite
from shadowgen.manifest import RunRecord, append_record
from shadowgen.object3d.cameras import perspective_topdown_camera
from shadowgen.report.images import save_png
from shadowgen.scene.cubes import rasterize_boxes
from shadowgen.scene.layers import load_layers
from shadowgen.scene.types import PaperCanvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    torch.set_num_threads(int(ex.get("cpu_threads", 2)))
    layers = load_layers(cfg.root / ex["layers"])
    boxes = OmegaConf.to_container(OmegaConf.load(cfg.root / ex["boxes"]).experiment.parts, resolve=True)
    window = PaperCanvas(layers.image_px, layers.window_extent, layers.window_center_xy)
    camera = perspective_topdown_camera(window, layers.camera_height)
    cubes, cube_alpha = rasterize_boxes(
        boxes, camera, float(layers.source["yaw_deg"]), layers.source["contact_xy"],
    )
    rgba = torch.from_numpy(np.ascontiguousarray(layers.object_rgba)).float() / 255
    shadow = torch.from_numpy(np.ascontiguousarray(layers.shadow)).float() / 255
    _gauss, visible, _foot = paper_composite(
        rgba, shadow, float(ex["shadow_gray"]), float(ex["shadow_threshold"]), float(ex["alpha_threshold"]),
    )
    mark = ex["mark"]
    ink = place_square(visible, SquareOnShadow(float(mark["x_frac"]), float(mark["y_frac"]), float(mark["half_frac"])))
    paper = torch.ones_like(cubes)
    gray = paper * float(ex["shadow_gray"])
    below = torch.where(visible[None], gray, paper)
    composite = cubes * cube_alpha[None] + below * (1 - cube_alpha[None])
    composite[:, ink] = 0
    lines = torch.ones_like(cubes)
    lines[:, ink] = 0
    out = cfg.root / ex["output_dir"] / ex["run_name"]
    composite_path, lines_path = out / "composite.png", out / "lines.png"
    save_png(composite, composite_path)
    save_png(lines, lines_path)
    print(f"ink {int(ink.sum())} cubes {int((cube_alpha > 0.5).sum())}", flush=True)
    append_record(cfg.paths.manifest, RunRecord(
        stage=ex["stage"], seed=cfg.seed, config=config_to_dict(cfg),
        outputs=[str(composite_path), str(lines_path)],
        metrics={"layers": ex["layers"], "ink": int(ink.sum()), "cube_pixels": int((cube_alpha > 0.5).sum())},
        notes="minecraft picture: flat-shaded boxes on the cast shadow of the same boxes",
    ))


if __name__ == "__main__":
    main()
