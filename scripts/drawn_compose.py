"""Composite each drawing with the shadow of its reshaped object (GPU for the shadow render; no
generation).

Usage (same --exp and overrides as scripts/drawn_targets.py):
  python -m shadowgen.gpu_guard -- python scripts/drawn_compose.py --exp configs/spikes/drawing_v3b.yaml <overrides>

For every job in <output_dir>/<fit_shadow.out_subdir>/jobs.jsonl whose reshape run finished
(<paths.outputs>/<fit_shadow.runs_subdir>/<run_name>/checkpoint.pt), the object before and after
reshaping is posed as in its family entry (turned by yaw about its contact point, lit from the
family's light), its shadow, footprint and colour are rendered on the family canvas, and
``match.assemble_match`` puts them under the erased drawing. Writes per job
<job dir>/{before,after}_{composite,lines,overlay}.png, one sheet ``sheet.png`` (rows = jobs;
columns = before composite | after composite | after overlay | lines) and one manifest record per
job. Every finished job is shown; nothing is selected.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.drawing.crisp_ink import CrispInkSpec
from shadowgen.manifest import RunRecord, append_record
from shadowgen.match.assemble_match import AssembleSpec, assemble_match
from shadowgen.match.fit import Transform
from shadowgen.match.parse import ParseSpec, parse_draft
from shadowgen.object3d.gaussians import activate, load_checkpoint
from shadowgen.object3d.pose import rotate_about_z
from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
from shadowgen.report.images import load_png, save_png
from shadowgen.report.sheets import contact_sheet
from shadowgen.scene.family import load_family
from shadowgen.scene.types import DirectionalLight, PaperCanvas

COLUMNS = ("before composite", "after composite", "after overlay", "lines")


def spec_of(cls, m):
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in m.items() if k in cls.__dataclass_fields__})


def posed_layers(checkpoint: Path, family, entry: int, light_azimuth: float, device: str):
    """(shadow (Hf, Hf), footprint (Hf, Hf), object_rgb (3, Hf, Hf)) of a checkpoint posed like a family entry."""
    params, payload = load_checkpoint(checkpoint, device)
    e = family.entries[entry]
    contact = [float(c) for c in family.source["contact_xy"]]
    canvas = PaperCanvas(family.canvas_px, family.canvas_px / family.px_per_world, (contact[0], contact[1]))
    with torch.no_grad():
        g = rotate_about_z(activate(params), e.yaw_deg, contact)
        layers = render_shadow_layers(g, DirectionalLight(light_azimuth, e.elevation_deg), canvas,
                                      ShadowSettings.from_spec(payload["config"]["experiment"]["export"]["shadow"]))
    return layers.shadow[0].cpu(), layers.footprint[0].cpu(), layers.object_rgb.cpu()   # as stored in families


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, fs = cfg.experiment, cfg.experiment["fit_shadow"]
    out = cfg.root / ex["output_dir"] / fs["out_subdir"]
    runs = cfg.paths.outputs / fs["runs_subdir"]
    pspec, aspec, crisp = (spec_of(ParseSpec, ex["match"]["parse"]), spec_of(AssembleSpec, ex["assemble"]),
                           spec_of(CrispInkSpec, ex["crisp_ink"]))
    family_dirs = {f"gaussians:{d.parent.name}": d for d in cfg.root.glob(fs["family_glob"])}

    grid, labels = [], []
    for job in map(json.loads, (out / "jobs.jsonl").read_text(encoding="utf-8").splitlines()):
        run = runs / job["run_name"]
        if not (run / "checkpoint.pt").exists():
            print(f"skip (not reshaped yet): {job['run_name']}", flush=True)
            continue
        family = load_family(family_dirs[job["family"]])
        row = next(r for r in map(json.loads, (cfg.root / ex["output_dir"] / ex["match"]["out_subdir"] / "rows.jsonl")
                                  .read_text(encoding="utf-8").splitlines())
                   if r["family"] == job["family"] and r["subject"] == job["subject"] and r["seed"] == job["seed"])
        draft = load_png(cfg.root / row["draft"], 3)
        region = parse_draft(draft, pspec).regions[row["region"]].mask
        t = Transform(row["theta"], row["scale"], row["tx"], row["ty"], row["mirror"])
        job_dir = out / Path(job["target"]).parent.relative_to(Path(ex["output_dir"]) / fs["out_subdir"])
        paths = {}
        for tag, ckpt in (("before", cfg.root / job["source_run"] / "checkpoint.pt"), ("after", run / "checkpoint.pt")):
            shadow, footprint, rgb = posed_layers(ckpt, family, job["entry"], float(fs["light_azimuth_deg"]), cfg.device)
            pic = assemble_match(draft, region, t, shadow, footprint, rgb, crisp, aspec)
            for kind in ("composite", "lines", "overlay"):
                paths[f"{tag}_{kind}"] = save_png(getattr(pic, kind), job_dir / f"{tag}_{kind}.png")
        grid.append([paths["before_composite"], paths["after_composite"], paths["after_overlay"], paths["after_lines"]])
        metrics = json.loads((run / "metrics.json").read_text())
        labels.append(f"{job['family'].split(':')[-1]} / {job['subject']} s{job['seed']}  "
                      f"IoU {metrics['iou_before']:.2f}->{metrics['iou_after']:.2f}")
        append_record(cfg.paths.manifest, RunRecord(
            stage=f"{fs['stage']}_compose", seed=int(job["seed"]), config=config_to_dict(cfg),
            outputs=[str(p) for p in paths.values()],
            metrics={**{k: job[k] for k in ("family", "subject", "seed", "entry")}, "reshape_run": str(run),
                     "iou_before": metrics["iou_before"], "iou_after": metrics["iou_after"],
                     "clip_before": metrics["clip_before"], "clip_after": metrics["clip_after"]},
            notes="every finished job composited; no selection",
        ))
    if grid:
        contact_sheet(grid, labels, list(COLUMNS), "drawing first, shadow fitted", int(ex["report"]["thumb_px"])).save(
            out / "sheet.png")
    print(f"{len(grid)} composited -> {out / 'sheet.png'}", flush=True)


if __name__ == "__main__":
    main()
