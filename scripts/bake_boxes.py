"""Bake a checkpoint of isotropic Gaussians filling axis-aligned boxes (CPU, no GPU).

Usage:
    python scripts/bake_boxes.py --exp configs/spikes/object_boxes_pig.yaml

Writes <outputs>/<output_subdir>/<run_name>/checkpoint.pt. The payload keeps
``config.experiment`` so ``scripts/render_scene_layers.py`` can read the shadow
settings, the raster settings, and the prompt. The shape is the boxes in the
config. This is not score distillation.
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.object3d.gaussians import init_box_fill, save_checkpoint
from shadowgen.object3d.ground import apply_vertical_shift, ground_offset

CONSTRUCTION = "axis-aligned boxes filled with isotropic gaussians; not score distillation"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args(argv))
    spec = cfg.experiment
    t0 = time.monotonic()
    params = init_box_fill({"parts": spec["parts"], **spec["fill"]}, "cpu")
    dz = ground_offset(params, float(spec["ground"]["opacity_threshold"]), float(spec["ground"]["quantile"]))
    apply_vertical_shift(params, dz)
    out_dir = cfg.paths.outputs / spec["output_subdir"] / spec["run_name"]
    checkpoint = out_dir / "checkpoint.pt"
    snapshot = config_to_dict(cfg)
    save_checkpoint(checkpoint, params, {
        "config": {"experiment": snapshot["experiment"]},
        "construction": CONSTRUCTION,
        "seed": cfg.seed,
    })
    with torch.no_grad():
        means = params["means"]
        lo = [float(v) for v in means.min(0).values]
        hi = [float(v) for v in means.max(0).values]
    metrics = {"n_gaussians": int(means.shape[0]), "ground_dz": dz, "means_min": lo, "means_max": hi,
               "construction": CONSTRUCTION}
    print(metrics, flush=True)
    append_record(cfg.paths.manifest, RunRecord(
        stage=spec["stage"], seed=cfg.seed, config=snapshot, outputs=[str(checkpoint)],
        metrics=metrics, notes=CONSTRUCTION, runtime_s=time.monotonic() - t0,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
