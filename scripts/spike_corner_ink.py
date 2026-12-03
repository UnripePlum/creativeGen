"""Draw sparse pen strokes on a trained object's corner view.

Usage (remote, GPU):
  python -m shadowgen.gpu_guard -- python scripts/spike_corner_ink.py --exp configs/spikes/drawing_corner.yaml
  python scripts/spike_corner_ink.py --exp ... --report-only

Each pair is one scene-layer directory (paper, gray shadow, perspective object) and one animal.
A composite that already exists is left in place. One manifest row per new image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from shadowgen.config import Config, add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.drawing.corner_scene import sampling_layers
from shadowgen.drawing.head_region import shadow_tip_disk
from shadowgen.drawing.zones import Zones
from shadowgen.manifest import RunRecord, append_record, read_records
from shadowgen.report.run_report import slug
from shadowgen.scene.layers import load_layers

METRIC_KEYS = ("ink_in_shadow", "ink_on_paper", "drawing", "composite", "clip_lines", "clip_composite")


def out_dir(cfg: Config) -> Path:
    return cfg.root / cfg.experiment["output_dir"] / cfg.experiment["run_name"]


def free_mask(head, zones):
    """Region the sampler may leave. ``tip`` is a disk at the shadow's far end; ``all`` is the canvas."""
    if head is None:
        return None
    mode = head.get("mode", "tip")
    if mode == "all":
        return zones.shadow.new_ones(zones.shadow.shape)
    if mode == "tip":
        return shadow_tip_disk(zones, float(head["radius_frac"]))
    raise ValueError(f"unknown head mode {mode!r}")


def scene_name(cfg: Config, rel: str) -> str:
    """Object name stored in the scene layers, not the parent directory."""
    name = load_layers(cfg.root / rel).source.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{rel} has no source name")
    return name


def generate_all(cfg: Config) -> None:
    from shadowgen.drawing.base_image import build_base
    from shadowgen.drawing.constrained_generator import ConstrainedSDXLGenerator
    from shadowgen.drawing.constrained_settings import ink_spec, method_specs, palette_spec
    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.drawing.types import DrawingRequest
    from shadowgen.metrics.clip_score import ClipScorer
    from shadowgen.metrics.concealment import concealment
    from shadowgen.models.registry import load_sdxl
    from shadowgen.report.images import save_png

    ex = cfg.experiment
    root = out_dir(cfg)
    size = int(cfg.models.sdxl.resolution)
    methods = method_specs(ex)
    snapshot = config_to_dict(cfg)
    gen = ConstrainedSDXLGenerator(
        SDXLAdapter(load_sdxl(cfg), size), methods, int(ex["sampler"]["steps"]),
        float(ex["sampler"]["guidance_scale"]), palette_spec(ex["palette"]), ink_spec(ex["ink"]),
        float(ex["metric"]["contour_px"]),
    )
    scorer = ClipScorer(ex["clip"]["model"], ex["clip"]["pretrained"], cfg.device, None)
    scenes = {}
    for pair in ex["pairs"]:
        rel = pair["layers"]
        if rel not in scenes:
            scenes[rel] = (scene_name(cfg, rel), sampling_layers(load_layers(cfg.root / rel), size))
    head = ex.get("head")

    for pair in ex["pairs"]:
        rel, subject = pair["layers"], pair["subject"]
        name, layers = scenes[rel]
        for method in ex["run_methods"]:
            for seed in ex["seeds"]:
                stem = Path("images") / method / slug(name) / slug(subject) / f"s{seed}"
                rel_png = {v: stem.with_name(f"{stem.name}_{v}.png") for v in ("composite", "lines", "raw", "base")}
                if (root / rel_png["composite"]).exists():
                    print(f"skip {method} {name} {subject} s{seed}", flush=True)
                    continue
                req = DrawingRequest(
                    method, ex["prompt"]["positive"].format(subject=subject), ex["prompt"]["negative"], int(seed),
                )
                zones = Zones.from_layers(layers)
                free = free_mask(head, zones)
                # A flat base keeps the photo out of the diffusion latent. The real object is
                # pasted back at assembly, so the model sees paper and a gray shadow, not a photo.
                flat = build_base(methods[method].base, zones, palette_spec(ex["palette"]), None) if ex.get("flat_base") else None
                res = gen.generate_detailed(layers, req, base=flat, free=free)
                d = res.drawing
                for view, path in rel_png.items():
                    save_png({"composite": d.composite, "lines": d.lines, "raw": res.raw, "base": d.known_image}[view],
                             root / path)
                texts = [t.format(subject=subject) for t in ex["clip"]["texts"]]
                conc = concealment(scorer, d.lines, d.contour, d.composite, texts, tuple(ex["metric"]["contour_rgb"]))
                append_record(cfg.paths.manifest, RunRecord(
                    stage=ex["stage"], seed=int(seed),
                    config={"run": snapshot, "case": {"object": name, "layers": rel, "subject": subject,
                                                      "method": method, "prompt": req.prompt,
                                                      "negative_prompt": req.negative_prompt}},
                    outputs=[str(root / p) for p in rel_png.values()],
                    metrics={"run_name": ex["run_name"], "object": name, "subject": subject, "method": method,
                             **{f"{k}_png": v.as_posix() for k, v in rel_png.items()},
                             "ink_in_shadow": res.ink_in_shadow, "ink_on_paper": res.ink_on_paper, **conc.as_dict()},
                    runtime_s=d.runtime_s, peak_vram_mib=d.peak_vram_mib,
                ))
                print(f"{method} {name:16s} {subject:16s} s{seed} {d.runtime_s:5.1f}s "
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
    index = {(r["method"], r["object"], r["subject"], r["seed"]): r for r in rows}
    pairs = [(scene_name(cfg, p["layers"]), p["subject"]) for p in ex["pairs"]]
    sheets = []
    for m in ex["run_methods"]:
        grid = [[(root / index[k]["composite_png"], root / index[k]["lines_png"]) if k in index else None
                 for k in ((m, name, subject, s) for s in ex["seeds"])] for name, subject in pairs]
        rel = Path("sheets") / f"{m}.png"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        pair_sheet(grid, [f"{name} / {subject}" for name, subject in pairs],
                   [f"seed {s}  (composite | lines)" for s in ex["seeds"]], m, ex["report"]["thumb_px"]).save(root / rel)
        sheets.append((m, rel.as_posix()))
    keys = (*METRIC_KEYS, "runtime_s", "peak_vram_mib")
    tables = {"per method": summarize(rows, ["method"], keys)}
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
