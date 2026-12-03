"""Spike 2: SD2 score distillation into 3D Gaussians, then shadows and exports.

Usage (wrap GPU runs in shadowgen.gpu_guard):
    python scripts/spike_object.py --exp configs/spikes/object_sds.yaml [key=value ...]
    python scripts/spike_object.py --determinism --exp configs/spikes/object_sds.yaml

Default mode trains one object (experiment.train), rests it on z = 0, and writes into
<outputs>/<experiment.output_subdir>/<experiment.run_name>/: checkpoint.pt, turntable.png,
turntable.mp4, topdown.png, shadows.png, shadows.json, history.json, index.html; and appends a
manifest record. ``--determinism`` trains experiment.determinism.iterations twice with the same
seed in one process and reports whether the parameters match exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.models.registry import load_sd2
from shadowgen.object3d import export
from shadowgen.object3d.gaussians import GAUSSIAN_KEYS, activate, save_checkpoint
from shadowgen.object3d.ground import apply_vertical_shift, ground_offset
from shadowgen.object3d.render import RasterSettings
from shadowgen.object3d.shadow import ShadowSettings
from shadowgen.object3d.train import seed_everything, train_object


def log(msg: str) -> None:
    print(msg, flush=True)


def run_train(cfg, out_dir) -> None:
    spec = cfg.experiment
    t0 = time.monotonic()
    seed_everything(cfg.seed)
    sd2 = load_sd2(cfg)
    result = train_object(spec, sd2, cfg.device, cfg.seed, log)
    del sd2
    torch.cuda.empty_cache()

    dz = ground_offset(result.params, float(spec["ground"]["opacity_threshold"]), float(spec["ground"]["quantile"]))
    apply_vertical_shift(result.params, dz)
    snapshot = config_to_dict(cfg)
    save_checkpoint(out_dir / "checkpoint.pt", result.params,
                    {"config": snapshot, "seed": cfg.seed, "iterations": result.iterations, "ground_shift": dz})

    g = activate(result.params)
    ex = spec["export"]
    raster = RasterSettings.from_spec(spec["render"]["raster"])
    shadow_settings = ShadowSettings.from_spec(ex["shadow"])
    files = {
        "turntable (8 views)": export.write_turntable_grid(g, ex["turntable"], raster, out_dir / "turntable.png"),
        "turntable video": export.write_turntable_video(g, ex["turntable"], raster, out_dir / "turntable.mp4"),
        "top-down view": export.write_topdown(g, ex["shadow"], shadow_settings, out_dir / "topdown.png"),
    }
    sheet, records = export.write_shadow_sheet(g, ex["shadow"], shadow_settings, out_dir / "shadows.png")
    files["cast shadows (rows: elevation, columns: azimuth)"] = sheet
    (out_dir / "shadows.json").write_text(json.dumps(records, indent=1))
    (out_dir / "history.json").write_text(json.dumps(result.history, indent=1))

    fds = [r["fractal_dimension"] for r in records if not math.isnan(r["fractal_dimension"])]
    metrics = {
        "train_minutes": round(result.seconds / 60, 2),
        "total_minutes": round((time.monotonic() - t0) / 60, 2),
        "iterations": result.iterations,
        "num_gaussians": len(result.params["means"]),
        "opaque_gaussians": int((torch.sigmoid(result.params["opacities"]) > 0.5).sum()),
        "peak_allocated_mib": round(result.peak_allocated_mib),
        "peak_reserved_mib": round(result.peak_reserved_mib),
        "ground_shift": round(dz, 4),
        "fd_min": min(fds) if fds else None,
        "fd_max": max(fds) if fds else None,
        "fd_mean": sum(fds) / len(fds) if fds else None,
        "guidance": spec["guidance"]["type"],
        "prompt": spec["object"]["prompt"],
        "seed": cfg.seed,
    }
    rel = {k: p.name for k, p in files.items()} | {"checkpoint": "checkpoint.pt", "shadow metrics": "shadows.json",
                                                   "training log": "history.json"}
    index = export.write_index_html(out_dir / "index.html", spec["run_name"], rel, metrics, records)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(json.dumps(metrics))
    append_record(cfg.paths.manifest, RunRecord(
        stage=spec["stage"], seed=cfg.seed, config=snapshot,
        outputs=[str(p) for p in [*files.values(), index, out_dir / "checkpoint.pt"]],
        metrics=metrics, runtime_s=result.seconds, peak_vram_mib=result.peak_reserved_mib,
        notes="spike run; no selection performed",
    ))


def run_determinism(cfg, out_dir) -> None:
    spec = dict(cfg.experiment)
    spec["train"] = dict(spec["train"]) | {"iterations": int(spec["determinism"]["iterations"])}
    sd2 = load_sd2(cfg)
    runs = []
    for _ in range(2):
        seed_everything(cfg.seed)
        runs.append(train_object(spec, sd2, cfg.device, cfg.seed, log).params)
    a, b = runs
    report = {"iterations": spec["train"]["iterations"], "seed": cfg.seed,
              "same_count": len(a["means"]) == len(b["means"])}
    if report["same_count"]:
        for k in GAUSSIAN_KEYS:
            report[f"{k}_exact"] = bool(torch.equal(a[k], b[k]))
            report[f"{k}_max_abs_diff"] = float((a[k] - b[k]).abs().max())
    (out_dir / "determinism.json").write_text(json.dumps(report, indent=1))
    log(json.dumps(report))
    append_record(cfg.paths.manifest, RunRecord(
        stage=spec["stage"] + "_determinism", seed=cfg.seed, config=config_to_dict(cfg),
        outputs=[str(out_dir / "determinism.json")], metrics=report,
    ))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--determinism", action="store_true")
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    cfg = load_config_from_args(args)
    out_dir = cfg.paths.outputs / cfg.experiment["output_subdir"] / cfg.experiment["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (run_determinism if args.determinism else run_train)(cfg, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
