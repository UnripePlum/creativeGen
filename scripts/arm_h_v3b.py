"""Arm H: constrained resampling of the Arm D top composites (GPU).

Usage:
  python -m shadowgen.gpu_guard -- python scripts/arm_h_v3b.py --exp configs/spikes/drawing_v3b.yaml
For each of the first ``arm_h.top_n`` entries of <match dir>/top_global.json, the assembled
composite is the SDEdit start of the composite-constrained sampler (zones from the framed shadow
and footprint masks), once per method in ``arm_h.methods`` (different start strengths). Writes
composite / lines / raw per (entry, method), one manifest record each, and a sheet whose rows show
D | H methods side by side (composites, then lines).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.pair_sheet import pair_sheet
from shadowgen.report.run_report import slug


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())

    from shadowgen.drawing.constrained_generator import ConstrainedSDXLGenerator
    from shadowgen.drawing.constrained_settings import ink_spec, method_specs, palette_spec
    from shadowgen.drawing.crisp_ink import CrispInkSpec
    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.drawing.types import DrawingRequest
    from shadowgen.models.registry import load_sdxl
    from shadowgen.report.images import load_png, save_png
    from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers

    ex = cfg.experiment
    h = ex["arm_h"]
    root = cfg.root / ex["output_dir"]
    mdir = root / ex["match"]["out_subdir"]
    out = root / h["out_subdir"]
    top = json.loads((mdir / "top_global.json").read_text(encoding="utf-8"))[: h["top_n"]]
    methods = method_specs(h)
    gen = ConstrainedSDXLGenerator(
        SDXLAdapter(load_sdxl(cfg), cfg.models.sdxl.resolution), methods, int(h["steps"]),
        float(h["guidance_scale"]), palette_spec(h["palette"]), ink_spec(h["ink"]), float(h["contour_px"]),
        CrispInkSpec(**ex["crisp_ink"]),
    )
    snapshot = config_to_dict(cfg)
    grid, labels = [], []
    for rank, r in enumerate(top, 1):
        pics = {k: mdir / v for k, v in r["pictures"].items()}
        comp = load_png(pics["composite"], 3)
        n = comp.shape[-1]
        layers = ShadowLayers(
            PaperCanvas(n, 1.0, (0.0, 0.0)), DirectionalLight(0.0, 45.0),   # canvas/light unused here
            (load_png(pics["shadowmask"], 1) > 0.5).float(), (load_png(pics["footprint"], 1) > 0.5).float(),
        )
        comps, lines = [pics["composite"]], [pics["lines"]]
        for name in methods:
            req = DrawingRequest(name, h["prompt"]["positive"].format(subject=r["subject"]),
                                 h["prompt"]["negative"], int(h["seed"]))
            res = gen.generate_detailed(layers, req, base=comp)
            stem = Path(slug(r["family"])) / slug(r["subject"]) / f"s{r['seed']}_{name}"
            rel = {v: stem.with_name(f"{stem.name}_{v}.png") for v in ("composite", "lines", "raw")}
            save_png(res.drawing.composite, out / rel["composite"])
            save_png(res.drawing.lines, out / rel["lines"])
            save_png(res.raw, out / rel["raw"])
            comps.append(out / rel["composite"])
            lines.append(out / rel["lines"])
            append_record(cfg.paths.manifest, RunRecord(
                h["stage"], int(h["seed"]),
                {"run": snapshot, "case": {"rank": rank, "family": r["family"], "subject": r["subject"],
                                           "draft_seed": r["seed"], "method": name, "prompt": req.prompt}},
                [str(out / p) for p in rel.values()],
                {"rank": rank, "family": r["family"], "subject": r["subject"], "method": name,
                 "ink_in_shadow": res.ink_in_shadow, "ink_on_paper": res.ink_on_paper},
                runtime_s=res.drawing.runtime_s, peak_vram_mib=res.drawing.peak_vram_mib,
            ))
            print(f"#{rank} {r['family']} {r['subject']} {name} {res.drawing.runtime_s:.1f}s", flush=True)
        grid.append([tuple(comps), tuple(lines)])
        labels.append(f"#{rank} {r['family']} / {r['subject']} s{r['seed']}  iou {r['iou']:.2f}")
    names = " | ".join(["D", *methods])
    pair_sheet(grid, labels, [f"composite: {names}", f"lines: {names}"], "Arm D vs Arm H", 220).save(out / "D_vs_H.png")
    print(f"sheet: {out / 'D_vs_H.png'}")


if __name__ == "__main__":
    main()
