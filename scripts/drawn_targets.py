"""Turn the best drawing-to-shadow matches into reshaping jobs: the erased body becomes the target
the object's shadow is fitted to (CPU; no generation).

Usage (same --exp and overrides as the match run it reads):
  python scripts/drawn_targets.py --exp configs/spikes/drawing_v3b.yaml <match overrides>

For each family, the ``fit_shadow.per_family`` best matches with distinct subjects (by match score)
are taken from <output_dir>/<match.out_subdir>/rows.jsonl. For each one it writes, under
<output_dir>/<fit_shadow.out_subdir>/<family>/<subject>_s<seed>/:
  target.png   the drawing's body region pulled into the family canvas by the match transform
  entry.png    the family entry's own shadow (frame check: reshaping toward it must start near IoU 1)
and appends one line of ``scripts/spike_reshape.py`` overrides per job to ``jobs.txt`` (and a
frame-check job for the first match, ``check_jobs.txt``). Nothing is selected for people here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.match.fit import Transform, warp_image
from shadowgen.match.parse import ParseSpec, parse_draft
from shadowgen.report.images import load_png, save_png
from shadowgen.scene.family import load_family

ROW_KEYS = ("subject", "seed", "family", "region", "entry", "elevation_deg", "yaw_deg", "score", "iou")


def slug(text: str) -> str:
    return text.replace(":", "-").replace(" ", "-").replace("_", "-")


def pick(rows: list[dict], per_family: int) -> list[dict]:
    """Best ``per_family`` rows per family by score, one per subject."""
    chosen: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: -r["score"]):
        got = chosen.setdefault(r["family"], [])
        if len(got) < per_family and r["subject"] not in {g["subject"] for g in got}:
            got.append(r)
    return [r for fam in sorted(chosen) for r in chosen[fam]]


def overrides(job: dict, fs: dict, target_name: str) -> str:
    """One shell-ready line of key=value overrides for scripts/spike_reshape.py."""
    t = f"{{kind: mask_file, path: {job['target']}, extent: {job['extent']}, rotate_deg: {job['yaw_deg']}}}"
    pairs = [
        f"experiment.source_run={job['source_run']}",
        f"experiment.output_subdir={fs['runs_subdir']}",
        f"experiment.run_name={job['run_name']}",
        f"experiment.light.azimuth_deg={float(fs['light_azimuth_deg']) - job['yaw_deg']}",
        f"experiment.light.elevation_deg={job['elevation_deg']}",
        f"experiment.canvas.size_px={fs['canvas_px']}",
        f"experiment.canvas.extent={job['extent']}",
        "experiment.compare_runs={}",
        f"experiment.target_name={target_name}",
        f"experiment.targets.{target_name}={t}",
    ]
    return " ".join(f"'{p}'" for p in pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, mc, fs = cfg.experiment, cfg.experiment["match"], cfg.experiment["fit_shadow"]
    base = cfg.root / ex["output_dir"]
    out = base / fs["out_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    pspec = ParseSpec(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in mc["parse"].items()
                         if k in ParseSpec.__dataclass_fields__})

    with (base / mc["out_subdir"] / "rows.jsonl").open(encoding="utf-8") as fh:
        rows = [r for r in map(json.loads, fh) if not r["rejected"]]
    family_dirs = {f"gaussians:{d.parent.name}": d for d in (cfg.root).glob(fs["family_glob"])}
    rows = [r for r in rows if r["family"] in family_dirs]

    jobs, lines, checks = [], [], []
    for r in pick(rows, int(fs["per_family"])):
        fam = load_family(family_dirs[r["family"]])
        extent = fam.canvas_px / fam.px_per_world
        parsed = parse_draft(load_png(cfg.root / r["draft"], 3), pspec)
        region = parsed.regions[r["region"]].mask
        t = Transform(r["theta"], r["scale"], r["tx"], r["ty"], r["mirror"])
        target = (warp_image(region[None].float(), t, fam.canvas_px) > 0.5).float()
        job_dir = out / slug(r["family"]) / f"{slug(r['subject'])}_s{r['seed']}"
        save_png(target, job_dir / "target.png")
        save_png((torch.from_numpy(fam.shadow[r["entry"]]).float()[None] / 255 > 0.5).float(), job_dir / "entry.png")
        job = {**{k: r[k] for k in ROW_KEYS}, "extent": extent,
               "source_run": str(Path(fam.source["checkpoint"]).parent),
               "target": str((job_dir / "target.png").relative_to(cfg.root)),
               "entry_mask": str((job_dir / "entry.png").relative_to(cfg.root)),
               "run_name": f"{slug(r['family'])}_{slug(r['subject'])}_s{r['seed']}"}
        jobs.append(job)
        lines.append(overrides(job, fs, "D"))
        if not checks:
            check = {**job, "target": job["entry_mask"], "run_name": job["run_name"] + "_framecheck"}
            checks.append(overrides(check, fs, "D") + f" 'experiment.train.iterations={int(fs['check_iterations'])}'")

    (out / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8")
    (out / "jobs.txt").write_text("".join(l + "\n" for l in lines), encoding="utf-8")
    (out / "check_jobs.txt").write_text("".join(l + "\n" for l in checks), encoding="utf-8")
    append_record(cfg.paths.manifest, RunRecord(
        stage=fs["stage"], seed=cfg.seed, config=config_to_dict(cfg),
        outputs=[str(out / "jobs.jsonl"), *[j["target"] for j in jobs]],
        metrics={"jobs": len(jobs), "families": sorted({j["family"] for j in jobs})},
        notes=f"top {fs['per_family']} matches per family by match score, distinct subjects; no human selection",
    ))
    print(f"{len(jobs)} jobs -> {out / 'jobs.txt'}", flush=True)


if __name__ == "__main__":
    main()
