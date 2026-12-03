"""Spike 1: can vanilla SDXL base draw a partial figure that a cast shadow completes?

Usage (remote, GPU):
  python -m shadowgen.gpu_guard -- python scripts/spike_drawing.py --exp configs/spikes/drawing_trainfree.yaml [k=v ...]
  python scripts/spike_drawing.py --exp ... --report-only      # rebuild the report from the manifest

For every (shape, subject, method, seed) in ``experiment.run`` it renders the shadow layers,
generates with the named training-free method, scores concealment with CLIP, saves
``lines`` / ``composite`` PNGs and appends one manifest record. Then it writes the report.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any, Iterator, Mapping

from shadowgen.config import Config, add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record, read_records
from shadowgen.report.run_report import build_run_report, slug
from shadowgen.scene.primitives import build_solid, sample_points
from shadowgen.scene.shadow import cast_shadow, fit_canvas
from shadowgen.scene.types import DirectionalLight, ShadowLayers

METRIC_KEYS = ("drawing", "composite", "clip_lines", "clip_lines_contour", "clip_composite")


def build_scene(sc: Mapping[str, Any], shape: str) -> ShadowLayers:
    light = DirectionalLight(**sc["light"])
    pts = sample_points(build_solid(sc["shapes"][shape]), sc["point_spacing"])
    canvas = fit_canvas(pts, light, sc["canvas_px"], sc["margin_frac"])
    return cast_shadow(pts, light, canvas, sc["point_radius_frac"] * sc["point_spacing"])


def cases(ex: Mapping[str, Any]) -> Iterator[tuple[str, str, str, int]]:
    run = ex["run"]
    for shape in run["shapes"]:
        subjects = list(ex["subjects"][shape])[: run["subjects_per_shape"]]
        for subject, method, seed in itertools.product(subjects, run["methods"], run["seeds"]):
            yield shape, subject, method, seed


def out_dir(cfg: Config) -> Path:
    return cfg.root / cfg.experiment["output_dir"] / cfg.experiment["run_name"]


def generate_all(cfg: Config) -> None:
    from shadowgen.drawing.generator import BlendedSDXLGenerator
    from shadowgen.drawing.known import build_known
    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.drawing.settings import known_style, method_specs, sampler_spec
    from shadowgen.drawing.types import DrawingRequest
    from shadowgen.metrics.clip_score import ClipScorer
    from shadowgen.metrics.concealment import concealment
    from shadowgen.models.registry import load_sdxl
    from shadowgen.report.images import save_png

    ex = cfg.experiment
    root = out_dir(cfg)
    style = known_style(ex["known"])
    methods = method_specs(ex["methods"], ex["resample"])
    snapshot = config_to_dict(cfg)

    scenes = {s: build_scene(ex["scene"], s) for s in ex["run"]["shapes"]}
    for shape, layers in scenes.items():
        save_png(layers.shadow, root / "scene" / f"{shape}_shadow.png")
        save_png(layers.footprint, root / "scene" / f"{shape}_footprint.png")
        for m in ex["run"]["methods"]:
            save_png(build_known(methods[m].known, layers, style).image, root / "scene" / f"{shape}_{m}_known.png")

    gen = BlendedSDXLGenerator(
        SDXLAdapter(load_sdxl(cfg), cfg.models.sdxl.resolution), methods, sampler_spec(ex["sampler"]), style
    )
    scorer = ClipScorer(ex["clip"]["model"], ex["clip"]["pretrained"], cfg.device, None)

    for shape, subject, method, seed in cases(ex):
        req = DrawingRequest(
            method=method,
            prompt=ex["prompt"]["positive"].format(subject=subject),
            negative_prompt=ex["prompt"]["negative"],
            seed=seed,
        )
        res = gen.generate(scenes[shape], req)
        stem = Path("images") / slug(shape) / slug(subject) / f"{method}_s{seed}"
        lines_rel, comp_rel = stem.with_name(stem.name + "_lines.png"), stem.with_name(stem.name + "_composite.png")
        save_png(res.lines, root / lines_rel)
        save_png(res.composite, root / comp_rel)
        texts = [t.format(subject=subject) for t in ex["clip"]["texts"]]
        conc = concealment(scorer, res.lines, res.contour, res.composite, texts, style.stroke_rgb)
        append_record(
            cfg.paths.manifest,
            RunRecord(
                stage=ex["stage"], seed=seed,
                config={"run": snapshot, "case": {"shape": shape, "subject": subject, "method": method,
                                                  "prompt": req.prompt, "negative_prompt": req.negative_prompt}},
                outputs=[str(root / lines_rel), str(root / comp_rel)],
                metrics={"run_name": ex["run_name"], "shape": shape, "subject": subject, "method": method,
                         "lines_png": lines_rel.as_posix(), "composite_png": comp_rel.as_posix(), **conc.as_dict()},
                runtime_s=res.runtime_s, peak_vram_mib=res.peak_vram_mib,
            ),
        )
        print(f"{shape:7s} {subject:12s} {method:13s} s{seed}  {res.runtime_s:5.1f}s "
              f"peak {res.peak_vram_mib or 0:7.0f}MiB  conc draw {conc.drawing:+.2f} comp {conc.composite:+.2f}",
              flush=True)


def report(cfg: Config) -> Path:
    ex = cfg.experiment
    rows = [
        {**r["metrics"], "seed": r["seed"]}
        for r in read_records(cfg.paths.manifest)
        if r["stage"] == ex["stage"] and r["metrics"].get("run_name") == ex["run_name"]
    ]
    return build_run_report(
        out_dir(cfg), rows, ex["run"]["methods"], ex["run"]["seeds"], METRIC_KEYS,
        ex["report"]["thumb_px"], f'{ex["report"]["title"]} [{ex["run_name"]}]',
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    if not args.report_only:
        generate_all(cfg)
    print(f"report: {report(cfg)}")


if __name__ == "__main__":
    main()
