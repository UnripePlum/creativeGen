"""Arm D steps 2-6 (CPU): parse drafts, match regions to shadow families, assemble, report.

Usage:
  python scripts/match_v3.py --exp configs/spikes/drawing_v3.yaml
Reads the drafts recorded in the manifest (stage ``drafts.stage``, phase "drafts"), builds the
primitive families if absent (and loads any family under ``families.extra_glob``), then writes
under <output_dir>/<match.out_subdir>/: ``rows.jsonl`` (one row per draft x family, every score
term), ``best_table.csv`` (best per family x subject), ``top_global.json`` (the global top N with
picture paths, input of Arm H), pictures for the best per family x
subject and the global top N, contact sheets, ``summary.json`` and ``index.html``. One manifest
record per row.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from shadowgen.config import Config, add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.drawing.crisp_ink import CrispInkSpec
from shadowgen.manifest import RunRecord, append_record, read_records
from shadowgen.match.assemble_match import AssembleSpec, assemble_match
from shadowgen.match.fit import Fit, FitSpec, Transform, elongation, fit
from shadowgen.match.parse import ParseSpec, ink_classes, parse_draft
from shadowgen.match.score import ScoreSpec, score_match
from shadowgen.report.html import write_index
from shadowgen.report.images import load_png, save_png
from shadowgen.report.pair_sheet import pair_sheet
from shadowgen.report.run_report import slug
from shadowgen.report.summary import summarize
from shadowgen.scene.family import ShadowFamily, load_family, save_family
from shadowgen.scene.primitive_family import primitive_family

SCORE_KEYS = ("score", "iou", "cover", "tail", "share")


def families(cfg: Config) -> dict[str, ShadowFamily]:
    fc = cfg.experiment["families"]
    root = cfg.root / fc["reuse_dir"] if fc.get("reuse_dir") else cfg.root / cfg.experiment["output_dir"] / fc["out_subdir"]
    out = {}
    for name, s in fc["shapes"].items():
        if fc.get("only") is not None and name not in fc["only"]:
            continue
        d = root / name
        if not (d / "family.json").exists():
            save_family(d, primitive_family(name, s["spec"], s["elevations_deg"], s["yaws_deg"], fc["canvas_px"],
                                            s["px_per_world"], fc["point_spacing"], fc["point_radius_frac"]))
        out[name] = load_family(d)
    for d in sorted(glob.glob(str(cfg.root / fc["extra_glob"]))):
        if Path(d, "family.json").exists():
            f = load_family(Path(d))
            out[f"{f.source['kind']}:{Path(d).parent.name}"] = f
    only = fc.get("only")
    return out if only is None else {k: v for k, v in out.items() if k in only}


def family_masks(f: ShadowFamily, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.from_numpy(f.shadow).float() / 255
    fp = torch.from_numpy(f.footprint).float() / 255
    s, fp = (F.adaptive_avg_pool2d(x[:, None], m)[:, 0] for x in (s, fp))
    return (s * (1 - fp)).clamp(0, 1), fp


def drafts(cfg: Config) -> list[dict[str, Any]]:
    d = cfg.experiment["drafts"]
    root = cfg.root / cfg.experiment["output_dir"] / "drafts"
    latest: dict[tuple, dict] = {}
    for r in read_records(cfg.paths.manifest):
        m = r.get("metrics", {})
        if r["stage"] == d["stage"] and m.get("phase") == "drafts":
            latest[(m["subject"], r["seed"])] = {"subject": m["subject"], "seed": r["seed"],
                                                "path": root / m["draft_png"], "template": m["template"]}
    return list(latest.values())


def _spec(cls, m: Mapping[str, Any], **override):
    return cls(**{k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in {**m, **override}.items()
                  if k in cls.__dataclass_fields__})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, mc = cfg.experiment, cfg.experiment["match"]
    out = cfg.root / ex["output_dir"] / mc["out_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    if mc.get("cpu_threads"):
        torch.set_num_threads(int(mc["cpu_threads"]))
    pspec = _spec(ParseSpec, mc["parse"])
    fspec = _spec(FitSpec, mc["fit"])
    sspec = _spec(ScoreSpec, mc["score"])
    aspec = _spec(AssembleSpec, ex["assemble"])
    crisp = _spec(CrispInkSpec, ex["crisp_ink"])
    fams = families(cfg)
    masks = {name: family_masks(f, mc["match_px"]) for name, f in fams.items()}
    elong = {name: torch.tensor([math.log(elongation(v > 0.5)) for v in vis]) for name, (vis, _) in masks.items()}
    k_pre = mc.get("prefilter_k")
    snapshot = config_to_dict(cfg)
    gen = torch.Generator().manual_seed(int(mc["fit"]["seed"]))

    rows, parsed_cache = [], {}
    for k, dr in enumerate(drafts(cfg)):
        img = load_png(dr["path"], 3)
        p = parse_draft(img, pspec)
        base = {"subject": dr["subject"], "seed": dr["seed"], "draft": str(dr["path"].relative_to(cfg.root))}
        if p.rejected:
            row = {**base, "family": None, "rejected": p.rejected}
            rows.append(row)
            append_record(cfg.paths.manifest, RunRecord(mc["stage"], dr["seed"], {"run": snapshot}, [base["draft"]], row))
            continue
        parsed_cache[(dr["subject"], dr["seed"])] = (dr["path"], p)
        classes = [ink_classes(p.ink, r.mask, mc["parse"]["boundary_band_px"]) for r in p.regions]
        for name, (vis, foot) in masks.items():
            best = None
            for ri, (reg, cls) in enumerate(zip(p.regions, classes)):
                idx = torch.arange(vis.shape[0])
                if k_pre is not None and k_pre < len(idx):
                    gap = (elong[name] - math.log(elongation(reg.mask))).abs()
                    idx = torch.argsort(gap)[:k_pre]
                for f0 in fit(reg.mask, vis[idx], fspec, gen):
                    f = Fit(int(idx[f0.entry]), f0.transform, f0.iou)
                    sc = score_match(f, reg.share, cls.features, cls.outside, foot[f.entry], vis[f.entry], sspec)
                    if best is None or sc.score > best[0].score:
                        best = (sc, f, ri, reg)
            sc, f, ri, reg = best
            e = fams[name].entries[f.entry]
            row = {**base, "family": name, "rejected": None, "region": ri, "region_kind": reg.kind,
                   "n_regions": len(p.regions), "entry": f.entry, "elevation_deg": e.elevation_deg,
                   "yaw_deg": e.yaw_deg, "theta": f.transform.theta, "scale": f.transform.scale,
                   "tx": f.transform.tx, "ty": f.transform.ty, "mirror": f.transform.mirror, **sc.as_dict()}
            rows.append(row)
            append_record(cfg.paths.manifest, RunRecord(mc["stage"], dr["seed"], {"run": snapshot}, [base["draft"]], row))
        print(f"[{k + 1}] {dr['subject']} s{dr['seed']}: {len(p.regions)} regions", flush=True)

    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ok = [r for r in rows if not r["rejected"]]
    best_by: dict[tuple, dict] = {}
    for r in ok:
        key = (r["family"], r["subject"])
        if key not in best_by or r["score"] > best_by[key]["score"]:
            best_by[key] = r
    top = sorted(ok, key=lambda r: -r["score"])[: mc["assemble_top_global"]]

    def picture(r: dict) -> dict[str, str]:
        path, p = parsed_cache[(r["subject"], r["seed"])]
        f = fams[r["family"]]
        e = r["entry"]
        t = Transform(r["theta"], r["scale"], r["tx"], r["ty"], r["mirror"])
        pic = assemble_match(
            load_png(path, 3), p.regions[r["region"]].mask, t,
            torch.from_numpy(f.shadow[e]).float() / 255, torch.from_numpy(f.footprint[e]).float() / 255,
            torch.from_numpy(f.object_rgb[e]).permute(2, 0, 1).float() / 255, crisp, aspec,
        )
        stem = Path("pictures") / slug(r["family"]) / slug(r["subject"]) / f"s{r['seed']}"
        rel = {v: stem.with_name(f"{stem.name}_{v}.png")
               for v in ("composite", "lines", "overlay", "draft", "shadowmask", "footprint")}
        save_png(pic.composite, out / rel["composite"])
        save_png(pic.lines, out / rel["lines"])
        save_png(pic.overlay, out / rel["overlay"])
        save_png(pic.shadow, out / rel["shadowmask"])
        save_png(pic.footprint, out / rel["footprint"])
        draft = load_png(path, 3)
        reg = F.interpolate(p.regions[r["region"]].mask[None, None].float(), size=draft.shape[-2:], mode="nearest")[0]
        tint = ex["assemble"]["region_tint"] * reg
        red = draft.new_tensor(list(ex["assemble"]["region_rgb"])).view(3, 1, 1)
        save_png(draft * (1 - tint) + red * tint, out / rel["draft"])
        r["ink_kept"] = pic.ink_kept
        r["pictures"] = {k: str(v) for k, v in rel.items()}
        return {k: str(v) for k, v in rel.items()}

    pics: dict[tuple, dict] = {}
    for r in list(best_by.values()) + top:
        key = (r["family"], r["subject"], r["seed"])
        if key not in pics:
            pics[key] = picture(r)
    for r in top:
        r.setdefault("pictures", pics[(r["family"], r["subject"], r["seed"])])
    (out / "top_global.json").write_text(json.dumps(top, indent=2), encoding="utf-8")

    subjects = list(ex["drafts"]["subjects"])
    fam_names = list(fams)
    tp = ex["report"]["thumb_px"]
    sheets = []
    for name in fam_names:
        grid = []
        labels = []
        for s in subjects:
            r = best_by.get((name, s))
            if r is None:
                grid.append([None])
                labels.append(f"{s}: no match")
                continue
            pk = pics[(name, s, r["seed"])]
            grid.append([tuple(out / pk[v] for v in ("composite", "lines", "draft"))])
            labels.append(f"{s}  s{r['seed']}  iou {r['iou']:.2f}  score {r['score']:.2f}  el {r['elevation_deg']:.0f} yaw {r['yaw_deg']:.0f}")
        rel = Path("sheets") / f"best_{slug(name)}.png"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        pair_sheet(grid, labels, ["composite | lines | draft (region tinted)"], f"best per subject: {name}", tp).save(out / rel)
        sheets.append((f"best per subject: {name}", rel.as_posix()))
    per_row = 4
    grid, labels = [], []
    for i in range(0, len(top), per_row):
        chunk = top[i: i + per_row]
        grid.append([tuple(out / pics[(r["family"], r["subject"], r["seed"])][v] for v in ("composite", "lines", "overlay"))
                     for r in chunk])
        labels.append("   |   ".join(f"#{i + j + 1} {r['family']} {r['subject']} s{r['seed']} iou {r['iou']:.2f} sc {r['score']:.2f}"
                                     for j, r in enumerate(chunk)))
    rel = Path("sheets") / "top_global.png"
    pair_sheet(grid, labels, ["composite | lines | overlay"] * per_row, f"global top {len(top)} by score", tp // 2).save(out / rel)
    sheets.insert(0, (f"global top {len(top)}", rel.as_posix()))

    with (out / "best_table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "subject", "seed", "iou", "score", "cover", "tail", "share", "region_kind",
                    "elevation_deg", "yaw_deg", "ink_kept"])
        for (name, s), r in sorted(best_by.items()):
            w.writerow([name, s, r["seed"], f"{r['iou']:.3f}", f"{r['score']:.3f}", f"{r['cover']:.3f}",
                        f"{r['tail']:.3f}", f"{r['share']:.3f}", r["region_kind"], r["elevation_deg"],
                        r["yaw_deg"], f"{r.get('ink_kept', float('nan')):.3f}"])
    rejected = {}
    for r in rows:
        if r["rejected"]:
            rejected[r["rejected"]] = rejected.get(r["rejected"], 0) + 1
    ious = {name: sorted(r["iou"] for r in ok if r["family"] == name) for name in fam_names}
    dist = {name: {"n": len(v), "min": v[0], "median": statistics.median(v), "p90": v[int(0.9 * (len(v) - 1))],
                   "max": v[-1]} for name, v in ious.items() if v}
    tables = {"best per family x subject": summarize(list(best_by.values()), ["family", "subject"], SCORE_KEYS),
              "all matches per family": summarize(ok, ["family"], SCORE_KEYS)}
    (out / "summary.json").write_text(json.dumps({
        "n_drafts": len({(r["subject"], r["seed"]) for r in rows}), "rejected": rejected,
        "iou_distribution": dist, "tables": tables}, indent=2), encoding="utf-8")
    write_index(out / "index.html", "Stage-3 round 3, Arm D: draft-match-assemble", tables, sheets)
    print(json.dumps({"rejected": rejected, "iou_distribution": dist}, indent=1))
    print(f"report: {out / 'index.html'}")


if __name__ == "__main__":
    main()
