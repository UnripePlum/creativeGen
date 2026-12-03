"""Paint one square pupil on a corner shadow that is already an animal (CPU).

Usage:
  python scripts/spike_square.py --exp configs/spikes/drawing_pig.yaml

Writes <output_dir>/<run_name>/composite.png and lines.png, and one manifest row.
The shadow is the body. The square is the only stroke.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.drawing.marks import SquareOnShadow, place_square
from shadowgen.drawing.place import paper_composite
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png
from shadowgen.scene.layers import load_layers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    torch.set_num_threads(int(ex.get("cpu_threads", 2)))
    mark = ex["mark"]
    spec = SquareOnShadow(float(mark["x_frac"]), float(mark["y_frac"]), float(mark["half_frac"]))
    layers = load_layers(cfg.root / ex["layers"])
    rgba = torch.from_numpy(np.ascontiguousarray(layers.object_rgba)).float() / 255
    shadow = torch.from_numpy(np.ascontiguousarray(layers.shadow)).float() / 255
    background, visible, _footprint = paper_composite(
        rgba, shadow, float(ex["shadow_gray"]), float(ex["shadow_threshold"]), float(ex["alpha_threshold"]),
    )
    ink = place_square(visible, spec)
    out = cfg.root / ex["output_dir"] / ex["run_name"]
    composite = background.clone()
    composite[:, ink] = 0
    lines = torch.ones_like(background)
    lines[:, ink] = 0
    composite_path, lines_path = out / "composite.png", out / "lines.png"
    save_png(composite, composite_path)
    save_png(lines, lines_path)
    on_shadow = int((ink & visible).sum())
    print(f"ink {int(ink.sum())} on_shadow {on_shadow}", flush=True)
    append_record(cfg.paths.manifest, RunRecord(
        stage=ex["stage"], seed=cfg.seed, config=config_to_dict(cfg),
        outputs=[str(composite_path), str(lines_path)],
        metrics={"layers": ex["layers"], "ink": int(ink.sum()), "on_shadow": on_shadow},
        notes="square pupil on a shadow cast by axis-aligned boxes; the shape is not score distillation",
    ))


if __name__ == "__main__":
    main()
