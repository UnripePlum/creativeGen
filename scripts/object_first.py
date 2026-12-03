"""Object first: shadow of a prompt-made object -> the lines it needs, drawn by SDXL around it.

1. select: every shadow of every object family under ``family_glob`` is framed
   (``objfirst.select.frame_box``) and scored by CLIP against ``subjects``; the best
   (object, pose, subject) picks are kept (``select.per_object``, ``select.top``).
2. draw: for each pick, ``ConstrainedSDXLGenerator`` starts from the shadow-only picture (base
   ``fill``) and samples with the shadow and the object held fixed, once per method x seed.
3. rank: CLIP "a drawing of {subject}" on composite and on lines alone; ``need`` = composite - lines.
Writes picks.json, per pick/method/seed composite/lines/raw PNGs, ranked.jsonl, sheet.png, and one
manifest record per drawing. Every drawing is kept; no selection is made here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.objfirst import select
from shadowgen.report.pair_sheet import pair_sheet


def load_families(root: Path, glob: str) -> list[dict]:
    out = []
    for d in sorted(root.glob(glob)):
        meta = json.loads((d / "family.json").read_text())
        z = np.load(d / "family.npz")
        out.append({"name": meta["source"]["name"], "dir": d, "meta": meta,
                    "shadow": torch.from_numpy(z["shadow"]).float() / 255,
                    "footprint": torch.from_numpy(z["footprint"]).float() / 255,
                    "object_rgb": torch.from_numpy(z["object_rgb"]).float().permute(0, 3, 1, 2) / 255})
    return out


def framed(fam: dict, i: int, frame: dict) -> dict:
    box = select.frame_box(fam["shadow"][i], fam["footprint"][i], float(frame["margin_frac"]))
    n = int(frame["size_px"])
    return {"box": box,
            "shadow": (select.crop(fam["shadow"][i][None], box, n) > 0.5).float(),
            "footprint": (select.crop(fam["footprint"][i][None], box, n) > 0.5).float(),
            "object_rgb": select.crop(fam["object_rgb"][i], box, n)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    out = cfg.paths.outputs / ex["output_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    subjects = [str(s) for s in ex["subjects"]]
    sel, frame = ex["select"], ex["frame"]

    from shadowgen.metrics.clip_score import ClipScorer
    from shadowgen.report.images import save_png
    scorer = ClipScorer(sel["clip"]["model"], sel["clip"]["pretrained"], cfg.device, None)

    # 1. select
    fams = load_families(cfg.root, str(ex["family_glob"]))
    rows, sils = [], []
    for f in fams:
        for e in f["meta"]["entries"]:
            i = int(e["index"])
            box = select.frame_box(f["shadow"][i], f["footprint"][i], float(frame["margin_frac"]))
            sils.append(select.silhouette(select.crop(f["shadow"][i][None], box, int(sel["score_px"]))))
            rows.append((f, e))
    texts = scorer.text_embeddings([sel["template"].format(subject=s) for s in subjects])
    raw = torch.cat([100.0 * (scorer.image_embeddings(sils[k:k + 64]) @ texts.T).cpu()
                     for k in range(0, len(sils), 64)])
    rel = select.relative_scores(raw)
    picks = select.pick(rel, [r[0]["name"] for r in rows], int(sel["per_object"]), int(sel["top"]))
    pick_rows = [{"rank": k + 1, "object": rows[r][0]["name"], "entry": rows[r][1], "subject": subjects[s],
                  "clip_rel": sc, "family": str(rows[r][0]["dir"])} for k, (r, s, sc) in enumerate(picks)]
    (out / "picks.json").write_text(json.dumps(pick_rows, indent=1))
    print(f"{len(rows)} shadows scored; picks:", *[f"{p['object']} y{p['entry']['yaw_deg']:.0f} "
          f"e{p['entry']['elevation_deg']:.0f} -> {p['subject']} ({p['clip_rel']:.2f})" for p in pick_rows], sep="\n  ")

    # 2. draw
    from shadowgen.drawing.constrained_generator import ConstrainedSDXLGenerator
    from shadowgen.drawing.constrained_settings import ink_spec, method_specs, palette_spec
    from shadowgen.drawing.crisp_ink import CrispInkSpec
    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.drawing.types import DrawingRequest
    from shadowgen.models.registry import load_sdxl
    from shadowgen.scene.types import DirectionalLight, PaperCanvas, ShadowLayers

    d = ex["draw"]
    methods = method_specs(d)
    gen = ConstrainedSDXLGenerator(SDXLAdapter(load_sdxl(cfg), cfg.models.sdxl.resolution), methods,
                                   int(d["steps"]), float(d["guidance_scale"]), palette_spec(d["palette"]),
                                   ink_spec(d["ink"]), float(d["contour_px"]), CrispInkSpec(**ex["crisp_ink"]))
    snapshot = config_to_dict(cfg)
    ranked, grid, labels = [], [], []
    for p, (r, s, _) in zip(pick_rows, picks):
        fam, entry = rows[r]
        fr = framed(fam, int(entry["index"]), frame)
        n = int(frame["size_px"])
        layers = ShadowLayers(PaperCanvas(n, n / float(fam["meta"]["px_per_world"]) * fr["box"][2] / n, (0.0, 0.0)),
                              DirectionalLight(180.0, float(entry["elevation_deg"])), fr["shadow"], fr["footprint"],
                              fr["object_rgb"])
        stem = Path(f"{p['rank']:02d}_{p['object']}_{p['subject'].replace(' ', '-')}")
        save_png(fr["shadow"].expand(3, -1, -1), out / stem / "shadow.png")
        comps, lines = [], []
        for name in methods:
            for seed in d["seeds"]:
                req = DrawingRequest(name, d["prompt"]["positive"].format(subject=p["subject"]),
                                     d["prompt"]["negative"], int(seed))
                res = gen.generate_detailed(layers, req)
                files = {v: save_png(getattr(res.drawing, v) if v != "raw" else res.raw,
                                     out / stem / f"{name}_s{seed}_{v}.png") for v in ("composite", "lines", "raw")}
                text = [ex["rank"]["template"].format(subject=p["subject"])]
                comp_p = float(scorer.score([res.drawing.composite], text)[0])
                lines_p = float(scorer.score([res.drawing.lines], text)[0])
                row = {**p, "method": name, "seed": int(seed), "composite_p": comp_p, "lines_p": lines_p,
                       "need": comp_p - lines_p, "ink_in_shadow": res.ink_in_shadow, "ink_on_paper": res.ink_on_paper,
                       "files": {k: str(v) for k, v in files.items()}}
                ranked.append(row)
                comps.append(files["composite"])
                lines.append(files["lines"])
                append_record(cfg.paths.manifest, RunRecord(
                    ex["stage"], int(seed), {"run": snapshot, "case": {k: row[k] for k in ("rank", "object", "entry", "subject", "method")}},
                    [str(v) for v in files.values()], {k: row[k] for k in ("composite_p", "lines_p", "need", "clip_rel")},
                    runtime_s=res.drawing.runtime_s, peak_vram_mib=res.drawing.peak_vram_mib,
                    notes="every drawing kept; CLIP numbers are for ordering only"))
                print(f"#{p['rank']} {p['object']} -> {p['subject']} {name} s{seed}: need {row['need']:.2f}", flush=True)
        grid.append([tuple(comps), tuple(lines)])
        labels.append(f"#{p['rank']} {p['object']} yaw {entry['yaw_deg']:.0f} elev {entry['elevation_deg']:.0f} -> {p['subject']}")
    with (out / "ranked.jsonl").open("w") as fh:
        for row in sorted(ranked, key=lambda x: -x["need"]):
            fh.write(json.dumps(row) + "\n")
    cols = [f"{m} s{s}" for m in methods for s in d["seeds"]]
    pair_sheet(grid, labels, ["composite: " + " | ".join(cols), "lines: " + " | ".join(cols)],
               "object first: shadow -> lines", int(ex["report"]["thumb_px"])).save(out / "sheet.png")
    print(f"sheet: {out / 'sheet.png'}")


if __name__ == "__main__":
    main()
