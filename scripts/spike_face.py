"""Set a drawn eye and beak on a rendered corner shadow (CPU).

Usage:
  python scripts/spike_face.py --exp configs/spikes/drawing_face.yaml

One manifest row per layers directory. An existing composite is left in place.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.drawing.face import FaceSpec, PlaceFaceSpec, extract_face, place_face
from shadowgen.drawing.place import paper_composite
from shadowgen.drawing.strokes import StrokeSpec
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import load_png, save_png
from shadowgen.scene.layers import load_layers


def _fields(cls, mapping):
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in mapping.items()
                  if k in cls.__dataclass_fields__})


def face_spec(ex) -> FaceSpec:
    block = ex["face"]
    return FaceSpec(
        ink_threshold=float(block["ink_threshold"]),
        border_frac=float(block["border_frac"]),
        body_open_px=int(block["body_open_px"]),
        beak_reach_px=float(block["beak_reach_px"]),
        beak_width_px=int(block["beak_width_px"]),
        strokes=_fields(StrokeSpec, block["strokes"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    torch.set_num_threads(int(ex.get("cpu_threads", 2)))
    root = cfg.root / ex["output_dir"] / ex["run_name"]
    spec = face_spec(ex)
    placed = _fields(PlaceFaceSpec, ex["place"])
    drawing = load_png(cfg.root / ex["drawing"], 3)
    eye, beak = extract_face(drawing, spec)
    if not bool(eye.any()):
        raise SystemExit("no eye in the drawing")
    snapshot = config_to_dict(cfg)
    for layers_path in ex["layers"]:
        layers = load_layers(cfg.root / layers_path)
        name = Path(layers_path).name
        stem = root / "images" / name
        composite_path, lines_path = stem / "composite.png", stem / "lines.png"
        if composite_path.exists():
            print(f"skip {name}", flush=True)
            continue
        rgba = torch.from_numpy(np.ascontiguousarray(layers.object_rgba)).float() / 255
        shadow = torch.from_numpy(np.ascontiguousarray(layers.shadow)).float() / 255
        background, visible, footprint = paper_composite(
            rgba, shadow, float(ex["shadow_gray"]), float(ex["shadow_threshold"]), float(ex["alpha_threshold"]),
        )
        ink = place_face(eye, beak, visible, footprint, placed)
        composite = background.clone()
        composite[:, ink] = 0
        lines = torch.ones_like(background)
        lines[:, ink] = 0
        save_png(composite, composite_path)
        save_png(lines, lines_path)
        on_shadow = int((ink & visible).sum())
        on_paper = int((ink & ~visible & ~footprint).sum())
        print(f"{name} ink {int(ink.sum())} on_shadow {on_shadow} on_paper {on_paper}", flush=True)
        append_record(cfg.paths.manifest, RunRecord(
            stage=ex["stage"], seed=cfg.seed, config=snapshot,
            outputs=[str(composite_path), str(lines_path)],
            metrics={"layers": layers_path, "ink": int(ink.sum()), "on_shadow": on_shadow, "on_paper": on_paper,
                     "eye": int(eye.sum()), "beak": int(beak.sum())},
        ))


if __name__ == "__main__":
    main()
