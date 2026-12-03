"""Place pen drawings onto rendered corner scenes (CPU).

Usage:
  python scripts/spike_place.py --exp configs/spikes/drawing_place.yaml

One manifest row per pair. A composite that already exists is left in place.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from shadowgen.config import Config, add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.drawing.place import PlaceSpec, paper_composite, place_drawing
from shadowgen.drawing.strokes import StrokeSpec
from shadowgen.manifest import RunRecord, append_record
from shadowgen.match.fit import FitSpec
from shadowgen.match.parse import ParseSpec
from shadowgen.match.score import ScoreSpec
from shadowgen.report.images import load_png, save_png
from shadowgen.report.run_report import slug
from shadowgen.scene.layers import load_layers


def _fields(cls, mapping):
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in mapping.items()
                  if k in cls.__dataclass_fields__})


def spec_from(ex) -> PlaceSpec:
    crop = ex["crop"]
    return PlaceSpec(
        parse=_fields(ParseSpec, ex["parse"]),
        fit=_fields(FitSpec, ex["fit"]),
        score=_fields(ScoreSpec, ex["score"]),
        match_px=int(ex["match_px"]),
        body_share=float(ex["body_share"]),
        paper_quantile=ex.get("paper_quantile"),
        ink_threshold=float(ex["ink_threshold"]),
        boundary_band_px=float(ex["boundary_band_px"]),
        max_feature_frac=float(ex["max_feature_frac"]),
        min_ink_area_px=int(ex["min_ink_area_px"]),
        crop_edge_frac=float(crop["edge_frac"]),
        crop_ink_threshold=float(crop["ink_threshold"]),
        crop_pad_frac=float(crop["pad_frac"]),
        crop_frame_frac=float(crop["frame_frac"]),
        strokes=_fields(StrokeSpec, ex["strokes"]) if ex.get("strokes") else None,
    )


def out_dir(cfg: Config) -> Path:
    return cfg.root / cfg.experiment["output_dir"] / cfg.experiment["run_name"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    torch.set_num_threads(int(ex.get("cpu_threads", 2)))
    root = out_dir(cfg)
    spec = spec_from(ex)
    snapshot = config_to_dict(cfg)
    generator = torch.Generator().manual_seed(int(cfg.seed))
    for pair in ex["pairs"]:
        name, subject = pair["object"], pair["subject"]
        stem = root / "images" / slug(name) / slug(subject)
        composite_path, lines_path = stem / "composite.png", stem / "lines.png"
        if composite_path.exists():
            print(f"skip {name} {subject}", flush=True)
            continue
        layers = load_layers(cfg.root / pair["layers"])
        rgba = torch.from_numpy(np.ascontiguousarray(layers.object_rgba)).float() / 255
        shadow = torch.from_numpy(np.ascontiguousarray(layers.shadow)).float() / 255
        background, visible, footprint = paper_composite(
            rgba, shadow, float(ex["shadow_gray"]), float(ex["shadow_threshold"]), float(ex["alpha_threshold"]),
        )
        placed = place_drawing(load_png(cfg.root / pair["draft"], 3), background, visible, footprint, spec, generator)
        save_png(placed.composite, composite_path)
        save_png(placed.lines, lines_path)
        append_record(cfg.paths.manifest, RunRecord(
            stage=ex["stage"], seed=int(cfg.seed),
            config={"run": snapshot, "case": {"object": name, "subject": subject, "layers": pair["layers"],
                                              "draft": pair["draft"]}},
            outputs=[str(composite_path), str(lines_path)],
            metrics={"run_name": ex["run_name"], "object": name, "subject": subject,
                     "iou": placed.iou, "score": placed.score, "rejected": placed.rejected or ""},
        ))
        print(f"{name:16} {subject:16} iou {placed.iou:.3f} score {placed.score:.3f} {placed.rejected or 'ok'}",
              flush=True)


if __name__ == "__main__":
    main()
