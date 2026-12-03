"""Stage-3 v2 smoke run: composite-constrained sampling over (pair, seed, method).

Usage (remote, GPU):
  python -m shadowgen.gpu_guard -- python scripts/spike_drawing_v2.py --exp configs/spikes/drawing_v2.yaml [k=v ...]
  python scripts/spike_drawing_v2.py --exp ... --report-only     # rebuild sheets/index from the manifest

Per image: composite / lines / raw decode PNGs and one manifest record with the settings, CLIP
concealment columns and ink coverage inside the shadow and on the paper. Then, per method, one
contact sheet whose cells show composite | lines, plus index.html and summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from shadowgen.config import Config, add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record, read_records
from shadowgen.report.run_report import slug
from shadowgen.scene.framing import frame_canvas
from shadowgen.scene.primitives import build_solid, sample_points
from shadowgen.scene.shadow import cast_shadow
from shadowgen.scene.types import DirectionalLight, ShadowLayers

METRIC_KEYS = ("ink_in_shadow", "ink_on_paper", "drawing", "composite", "clip_lines", "clip_composite")


def build_scene(sc: Mapping[str, Any], shape: str) -> ShadowLayers:
    light = DirectionalLight(**sc["light"])
    pts = sample_points(build_solid(sc["shapes"][shape]), sc["point_spacing"])
    radius = sc["point_radius_frac"] * sc["point_spacing"]
    fr = sc["framing"]
    canvas = frame_canvas(pts, light, sc["canvas_px"], fr["target_shadow_frac"], fr["margin_frac"], radius, fr["tie_sign"])
    return cast_shadow(pts, light, canvas, radius)


def out_dir(cfg: Config) -> Path:
    return cfg.root / cfg.experiment["output_dir"] / cfg.experiment["run_name"]


def generate_all(cfg: Config) -> None:
    from shadowgen.drawing.constrained_generator import ConstrainedSDXLGenerator
    from shadowgen.drawing.crisp_ink import CrispInkSpec
    from shadowgen.drawing.constrained_settings import ink_spec, method_specs, palette_spec
    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.drawing.types import DrawingRequest
    from shadowgen.metrics.clip_score import ClipScorer
    from shadowgen.metrics.concealment import concealment
    from shadowgen.models.registry import load_sdxl
    from shadowgen.report.images import save_png

    ex = cfg.experiment
    root = out_dir(cfg)
    methods = method_specs(ex)
    snapshot = config_to_dict(cfg)
    shapes = sorted({p["shape"] for p in ex["pairs"]})
    scenes = {s: build_scene(ex["scene"], s) for s in shapes}
    for s, layers in scenes.items():
        save_png(layers.shadow, root / "scene" / f"{s}_shadow.png")
        save_png(layers.footprint, root / "scene" / f"{s}_footprint.png")

    gen = ConstrainedSDXLGenerator(
        SDXLAdapter(load_sdxl(cfg), cfg.models.sdxl.resolution), methods, int(ex["sampler"]["steps"]),
        float(ex["sampler"]["guidance_scale"]), palette_spec(ex["palette"]), ink_spec(ex["ink"]),
        float(ex["metric"]["contour_px"]),
        None if ex.get("crisp_ink") is None else CrispInkSpec(**ex["crisp_ink"]),
    )
    scorer = ClipScorer(ex["clip"]["model"], ex["clip"]["pretrained"], cfg.device, None)

    for pair in ex["pairs"]:
        shape, subject = pair["shape"], pair["subject"]
        for method in ex["run_methods"]:
            for seed in ex["seeds"]:
                req = DrawingRequest(method, ex["prompt"]["positive"].format(subject=subject),
                                     ex["prompt"]["negative"], seed)
                res = gen.generate_detailed(scenes[shape], req)
                d = res.drawing
                stem = Path("images") / method / slug(shape) / slug(subject) / f"s{seed}"
                rel = {v: stem.with_name(f"{stem.name}_{v}.png") for v in ("composite", "lines", "raw", "base")}
                save_png(d.composite, root / rel["composite"])
                save_png(d.lines, root / rel["lines"])
                save_png(res.raw, root / rel["raw"])
                save_png(d.known_image, root / rel["base"])
                texts = [t.format(subject=subject) for t in ex["clip"]["texts"]]
                conc = concealment(scorer, d.lines, d.contour, d.composite, texts, tuple(ex["metric"]["contour_rgb"]))
                append_record(cfg.paths.manifest, RunRecord(
                    stage=ex["stage"], seed=seed,
                    config={"run": snapshot, "case": {"shape": shape, "subject": subject, "method": method,
                                                      "prompt": req.prompt, "negative_prompt": req.negative_prompt}},
                    outputs=[str(root / p) for p in rel.values()],
                    metrics={"run_name": ex["run_name"], "shape": shape, "subject": subject, "method": method,
                             **{f"{k}_png": v.as_posix() for k, v in rel.items()},
                             "ink_in_shadow": res.ink_in_shadow, "ink_on_paper": res.ink_on_paper,
                             **conc.as_dict()},
                    runtime_s=d.runtime_s, peak_vram_mib=d.peak_vram_mib,
                ))
                print(f"{method} {shape:6s} {subject:16s} s{seed} {d.runtime_s:5.1f}s peak {d.peak_vram_mib or 0:6.0f}MiB "
                      f"ink in {res.ink_in_shadow:.3f} out {res.ink_on_paper:.3f}", flush=True)


def report(cfg: Config) -> Path:
    from shadowgen.report.html import write_index
    from shadowgen.report.pair_sheet import pair_sheet
    from shadowgen.report.summary import summarize

    ex = cfg.experiment
    root = out_dir(cfg)
    rows = [
        {**r["metrics"], "seed": r["seed"], "runtime_s": r["runtime_s"], "peak_vram_mib": r["peak_vram_mib"] or 0.0}
        for r in read_records(cfg.paths.manifest)
        if r["stage"] == ex["stage"] and r["metrics"].get("run_name") == ex["run_name"]
    ]
    index = {(r["method"], r["shape"], r["subject"], r["seed"]): r for r in rows}
    pairs = [(p["shape"], p["subject"]) for p in ex["pairs"]]
    sheets = []
    for m in ex["run_methods"]:
        grid = [[(root / index[k]["composite_png"], root / index[k]["lines_png"]) if k in index else None
                 for k in ((m, sh, su, s) for s in ex["seeds"])] for sh, su in pairs]
        rel = Path("sheets") / f"{m}.png"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        pair_sheet(grid, [f"{sh} / {su}" for sh, su in pairs], [f"seed {s}  (composite | lines)" for s in ex["seeds"]],
                   m, ex["report"]["thumb_px"]).save(root / rel)
        sheets.append((m, rel.as_posix()))
    keys = (*METRIC_KEYS, "runtime_s", "peak_vram_mib")
    tables = {"per method": summarize(rows, ["method"], keys), "per method x shape": summarize(rows, ["method", "shape"], keys)}
    (root / "summary.json").write_text(json.dumps({"n_images": len(rows), "tables": tables}, indent=2), encoding="utf-8")
    page = root / "index.html"
    write_index(page, f'{ex["report"]["title"]} [{ex["run_name"]}]', tables, sheets)
    return page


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
