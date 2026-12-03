"""Stage-4 spike: reshape a trained Gaussian object so its shadow matches a procedural target.

Usage (wrap GPU runs in shadowgen.gpu_guard):
    python scripts/spike_reshape.py --exp configs/spikes/object_reshape.yaml experiment.run_name=t2_mid
    python scripts/spike_reshape.py --calibrate --exp configs/spikes/object_reshape.yaml
    python scripts/spike_reshape.py --summary --exp configs/spikes/object_reshape.yaml

Default mode writes into <outputs>/<output_subdir>/<run_name>/: checkpoint.pt, comparison.png
(target | shadow before | shadow after, turntables before and after), turntable_{before,after}.png,
shadows_{before,after}.png, target.png, metrics.json, history.json, index.html, and a manifest row.
``--calibrate`` writes calibration/ with every target drawn over the current shadow and the
per-term gradient norms used to pick the weights. ``--summary`` writes index.html over all runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.metrics.clip_score import ClipScorer
from shadowgen.models.registry import load_sd2
from shadowgen.object3d import export
from shadowgen.object3d.gaussians import activate, load_checkpoint, save_checkpoint
from shadowgen.object3d.objective import DistillationObjective
from shadowgen.object3d.pose import contact_center
from shadowgen.object3d.render import RasterSettings
from shadowgen.object3d.deformation import Deformation, FreeDeformation, LatticeDeformation
from shadowgen.object3d.cameras import turntable_cameras
from shadowgen.object3d.floaters import floater_area_frac, main_component
from shadowgen.object3d.lattice import Lattice, LatticeBox
from shadowgen.object3d.reshape import gradient_norms, reshape_object
from shadowgen.object3d.reshape_report import shadow_tile, target_tile, write_comparison, write_summary_html
from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
from shadowgen.object3d.shadow_match import hard_iou
from shadowgen.object3d.targets import target_mask
from shadowgen.object3d.train import seed_everything
from shadowgen.scene.types import DirectionalLight, PaperCanvas

SUMMARY_COLUMNS = ("run", "parameterization", "target", "w_obj", "w_match", "w_reg", "iou_before", "iou_after",
                   "clip_before", "clip_after", "floater_area_frac", "n_components", "lattice_smooth", "lattice_mag",
                   "lattice_max", "minutes", "peak_reserved_mib", "num_gaussians")


def log(msg: str) -> None:
    print(msg, flush=True)


class Setup:
    """Everything a run needs, derived from the config and the source checkpoint."""

    def __init__(self, cfg):
        ex = cfg.experiment
        self.cfg, self.ex = cfg, ex
        self.src_dir = cfg.root / ex["source_run"]
        self.params, payload = load_checkpoint(self.src_dir / "checkpoint.pt", cfg.device)
        self.src = payload["config"]["experiment"]
        self.reference = {k: v.detach().clone() for k, v in self.params.items()}
        self.contact = contact_center(self.params, float(ex["contact"]["opacity_threshold"]), float(ex["contact"]["band"]))
        self.canvas = PaperCanvas(int(ex["canvas"]["size_px"]), float(ex["canvas"]["extent"]), self.contact)
        self.light = DirectionalLight(float(ex["light"]["azimuth_deg"]), float(ex["light"]["elevation_deg"]))
        self.settings = ShadowSettings.from_spec(self.src["export"]["shadow"])
        self.raster = RasterSettings.from_spec(self.src["render"]["raster"])
        with torch.no_grad():
            self.before = self.shadow(activate(self.params), None)

    def shadow(self, g, covars=None) -> torch.Tensor:
        return render_shadow_layers(g, self.light, self.canvas, self.settings, covars).shadow

    def deformation(self) -> Deformation:
        ex, kind = self.ex, self.ex["parameterization"]
        if kind == "free":
            return FreeDeformation(self.params, self.reference, ex["train"]["lr"], ex["anchor"],
                                   float(ex["weights"]["reg"]), self.src["bounds"])
        if kind == "lattice":
            lt = ex["lattice"]
            box = LatticeBox.around(self.params["means"].detach(), torch.sigmoid(self.params["opacities"].detach()),
                                    float(lt["opacity_threshold"]), float(lt["margin"]))
            lattice = Lattice(box, lt["resolution"], float(lt["max_displacement"]), bool(lt["pin_floor"]),
                              self.cfg.device)
            return LatticeDeformation(self.reference, lattice, float(lt["lr"]), float(lt["w_smooth"]),
                                      float(lt["w_mag"]))
        raise ValueError(f"unknown parameterization {kind!r}")

    def floaters(self, params) -> dict:
        """Visible-floater measure (object3d.floaters), on the source run's turntable views."""
        f = self.ex["floaters"]
        g = activate({k: v.detach() for k, v in params.items()})
        main, n_components = main_component(g.means, g.opacities, float(f["density_threshold"]), float(f["voxel"]))
        cams = turntable_cameras(self.src["export"]["turntable"], int(f["views"]), int(f["size"]))
        area = floater_area_frac(g, main, cams, self.raster, float(f["alpha_threshold"]))
        return {"n_components": n_components, "floater_area_frac": area}

    def target(self, name: str) -> torch.Tensor:
        spec = dict(self.ex["targets"][name])
        if spec["kind"] == "mask_file":
            spec["path"] = str(self.cfg.root / spec["path"])
        return target_mask(spec, self.canvas, self.light, self.before, self.contact)

    def objective(self, sd2) -> DistillationObjective:
        spec = dict(self.src) | {"guidance": self.ex["guidance"],
                                 "train": dict(self.src["train"]) | {"batch_size": self.ex["train"]["batch_size"]}}
        seed = self.cfg.seed
        return DistillationObjective(spec, sd2, self.cfg.device, torch.Generator().manual_seed(seed),
                                     torch.Generator(self.cfg.device).manual_seed(seed))

    def tile(self, shadow: torch.Tensor, target: torch.Tensor):
        r = self.ex["report"]
        return shadow_tile(shadow, target, r["paper_rgb"], float(r["darkness"]), r["outline_rgb"])


def clip_scores(setup: Setup, param_sets: dict) -> dict[str, float]:
    c = setup.ex["clip"]
    scorer = ClipScorer(c["model"], c["pretrained"], setup.cfg.device, None)
    out = {}
    for name, p in param_sets.items():
        frames = export.orbit_frames(activate(p), setup.src["export"]["turntable"], setup.raster, int(c["views"]))
        out[name] = float(scorer.score(frames, [setup.src["object"]["prompt"]]).mean())
    del scorer
    torch.cuda.empty_cache()
    return out


def run(cfg, out_dir: Path) -> None:
    t0 = time.monotonic()
    seed_everything(cfg.seed)
    s = Setup(cfg)
    ex = s.ex
    target = s.target(ex["target_name"])
    sd2 = load_sd2(cfg) if float(ex["weights"]["obj"]) > 0 else None
    objective = s.objective(sd2) if sd2 is not None else None
    deform = s.deformation()
    result = reshape_object(deform, objective, s.shadow, target, ex, log)
    lattice_terms = deform.regularization()[1] if isinstance(deform, LatticeDeformation) else {}
    del objective, sd2
    torch.cuda.empty_cache()

    with torch.no_grad():
        after = s.shadow(activate(result.params))
    snapshot = config_to_dict(cfg)
    save_checkpoint(out_dir / "checkpoint.pt", result.params,
                    {"config": {"experiment": s.src}, "reshape_config": snapshot, "seed": cfg.seed,
                     "iterations": result.iterations,
                     "lattice": deform.lattice.state() if isinstance(deform, LatticeDeformation) else None})
    tt, sh = s.src["export"]["turntable"], s.src["export"]["shadow"]
    files = {}
    for tag, p in (("before", s.reference), ("after", result.params)):
        g = activate(p)
        files[f"turntable {tag}"] = export.write_turntable_grid(g, tt, s.raster, out_dir / f"turntable_{tag}.png")
        files[f"shadow sheet {tag}"] = export.write_shadow_sheet(g, sh, s.settings, out_dir / f"shadows_{tag}.png")[0]
    tiles = {"target": target_tile(target), "shadow before": s.tile(s.before, target),
             "shadow after": s.tile(after, target)}
    Image.fromarray(tiles["target"]).save(out_dir / "target.png")
    rows = {"turntable before": out_dir / "turntable_before.png",
            f"turntable after ({ex['parameterization']})": out_dir / "turntable_after.png"}
    other = ex["compare_runs"].get(ex["target_name"])
    if other:
        rows[f"turntable after ({other})"] = cfg.root / other / "turntable_after.png"
    files["comparison"] = write_comparison(out_dir / "comparison.png", tiles, rows)
    clip = clip_scores(s, {"before": s.reference, "after": result.params})
    thr = float(ex["iou_threshold"])
    w = ex["weights"]
    metrics = {
        "run": ex["run_name"], "parameterization": ex["parameterization"], "target": ex["target_name"],
        "source_run": ex["source_run"],
        "w_obj": float(w["obj"]), "w_match": float(w["match"]),
        "w_reg": float(w["reg"]) if ex["parameterization"] == "free" else None,
        **s.floaters(result.params), **lattice_terms,
        "iou_before": hard_iou(s.before, target, thr), "iou_after": hard_iou(after, target, thr),
        "clip_before": clip["before"], "clip_after": clip["after"],
        "minutes": round(result.seconds / 60, 2), "total_minutes": round((time.monotonic() - t0) / 60, 2),
        "iterations": result.iterations, "num_gaussians": len(result.params["means"]),
        "peak_allocated_mib": round(result.peak_allocated_mib), "peak_reserved_mib": round(result.peak_reserved_mib),
        "light": dict(ex["light"]), "contact_xy": list(s.contact), "seed": cfg.seed,
        "comparison": f"{ex['run_name']}/comparison.png",
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out_dir / "history.json").write_text(json.dumps(result.history, indent=1))
    rel = {k: p.name for k, p in files.items()} | {"checkpoint": "checkpoint.pt", "training log": "history.json"}
    index = export.write_index_html(out_dir / "index.html", ex["run_name"], rel, metrics, [])
    log(json.dumps(metrics))
    append_record(cfg.paths.manifest, RunRecord(
        stage=ex["stage"], seed=cfg.seed, config=snapshot,
        outputs=[str(p) for p in [*files.values(), index, out_dir / "checkpoint.pt"]],
        metrics=metrics, runtime_s=result.seconds, peak_vram_mib=result.peak_reserved_mib,
        notes="spike run; no selection performed",
    ))


def calibrate(cfg, out_dir: Path) -> None:
    seed_everything(cfg.seed)
    s = Setup(cfg)
    previews = {}
    for name in s.ex["targets"]:
        target = s.target(name)
        previews[name] = {"iou_with_current": hard_iou(s.before, target, float(s.ex["iou_threshold"])),
                          "area_frac": float(target.mean())}
        Image.fromarray(s.tile(s.before, target)).save(out_dir / f"target_{name}.png")
    sd2 = load_sd2(cfg)
    rows = gradient_norms(s.deformation(), s.objective(sd2), s.shadow, s.target(s.ex["target_name"]),
                          int(s.ex["calibration"]["iterations"]))
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    report = {"parameterization": s.ex["parameterization"], "targets": previews,
              "target_for_norms": s.ex["target_name"], "grad_norms": rows, "mean": mean,
              "balanced_w_obj_for_w_match_1": mean["grad_match"] / mean["grad_obj"]}
    (out_dir / "calibration.json").write_text(json.dumps(report, indent=1))
    log(json.dumps({k: v for k, v in report.items() if k != "grad_norms"}))
    append_record(cfg.paths.manifest, RunRecord(
        stage=s.ex["stage"] + "_calibration", seed=cfg.seed, config=config_to_dict(cfg),
        outputs=[str(out_dir / "calibration.json")], metrics={"mean": mean, "targets": previews},
    ))


def summary(cfg, root: Path) -> None:
    """Index of all runs under ``root`` with the floater measure recomputed from each checkpoint (no training)."""
    s = Setup(cfg)
    source = {"run": f"(source) {cfg.experiment['source_run']}", **s.floaters(s.params)}
    rows = [source]
    for p in sorted(root.glob("*/metrics.json")):
        row = json.loads(p.read_text())
        params, _ = load_checkpoint(p.parent / "checkpoint.pt", cfg.device)
        stats = s.floaters(params)  # recomputed so every run uses the current floater settings
        (p.parent / "floaters.json").write_text(json.dumps(stats | {"settings": dict(cfg.experiment["floaters"])}, indent=1))
        row |= stats
        rows.append(row)
    (root / "summary.json").write_text(json.dumps(rows, indent=1))
    path = write_summary_html(root / "index.html", rows, SUMMARY_COLUMNS)
    log(f"wrote {path} ({len(rows) - 1} runs)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--summary", action="store_true")
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    cfg = load_config_from_args(args)
    root = cfg.paths.outputs / cfg.experiment["output_subdir"]
    if args.summary:
        summary(cfg, root)
        return 0
    out_dir = root / ("calibration" if args.calibrate else cfg.experiment["run_name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (calibrate if args.calibrate else run)(cfg, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
