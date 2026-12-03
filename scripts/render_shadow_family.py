"""Write a trained Gaussian object's shadow family (scene.family format) plus a preview sheet.

Usage (wrap in shadowgen.gpu_guard; needs the GPU for gsplat, not SD2):
    python scripts/render_shadow_family.py --exp configs/spikes/object_family.yaml \
        experiment.source_run=outputs/spikes/object_sds/vase_sds_v3

Reads <source_run>/checkpoint.pt and writes <source_run>/<output_dirname>/ (family.json,
family.npz via ``scene.family.save_family``) and preview.png (rows = elevations, columns = yaws,
shadow on paper with the object's top view). Appends a manifest row.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch
from PIL import Image
from torchvision.utils import make_grid

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.object3d.family_export import render_family
from shadowgen.object3d.gaussians import activate, load_checkpoint
from shadowgen.object3d.pose import contact_center
from shadowgen.object3d.shadow import ShadowSettings
from shadowgen.scene.family import load_family, save_family


def preview(family, spec) -> torch.Tensor:
    """(3, H', W') grid of shadow-on-paper composites with the premultiplied top view on top."""
    paper = torch.tensor(spec["paper_rgb"], dtype=torch.float32).view(1, 3, 1, 1)
    shadow = torch.from_numpy(family.shadow).float()[:, None] / 255
    foot = torch.from_numpy(family.footprint).float()[:, None] / 255
    rgb = torch.from_numpy(family.object_rgb).float().permute(0, 3, 1, 2) / 255
    tiles = rgb + (1 - foot) * paper * (1 - float(spec["darkness"]) * shadow)
    px = int(spec["tile_px"])
    tiles = torch.nn.functional.interpolate(tiles, size=(px, px), mode="area")
    n_yaw = len({e.yaw_deg for e in family.entries})
    return make_grid(tiles, nrow=n_yaw, padding=2, pad_value=0.5)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args(argv))
    ex = cfg.experiment
    t0 = time.monotonic()
    src_dir = cfg.root / ex["source_run"]
    params, payload = load_checkpoint(src_dir / "checkpoint.pt", cfg.device)
    src = payload["config"]["experiment"]
    contact = contact_center(params, float(ex["contact"]["opacity_threshold"]), float(ex["contact"]["band"]))
    source = {"kind": "gaussians", "name": src_dir.name, "checkpoint": str(ex["source_run"]) + "/checkpoint.pt",
              "prompt": src["object"]["prompt"], "contact_xy": list(contact)}
    family = render_family(activate(params), contact, ex["family"], ShadowSettings.from_spec(src["export"]["shadow"]),
                           source)
    out_dir = save_family(src_dir / ex["output_dirname"], family)
    load_family(out_dir)  # round-trip validation through the shared reader
    grid = preview(family, ex["preview"])
    Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).round().astype("uint8")).save(out_dir / "preview.png")
    metrics = {"entries": len(family.entries), "canvas_px": family.canvas_px, "px_per_world": family.px_per_world,
               "contact_xy": list(contact), "seconds": round(time.monotonic() - t0, 1),
               "mean_shadow_area_frac": float(family.shadow.astype("float32").mean() / 255)}
    print(json.dumps(metrics), flush=True)
    append_record(cfg.paths.manifest, RunRecord(
        stage=ex["stage"], seed=cfg.seed, config=config_to_dict(cfg),
        outputs=[str(out_dir / "family.json"), str(out_dir / "family.npz"), str(out_dir / "preview.png")],
        metrics=metrics, runtime_s=time.monotonic() - t0,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
