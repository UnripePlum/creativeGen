"""Drawing first, object made for it: the erased body of a generated drawing becomes the shadow, and
a 3D object is generated to cast exactly that shadow.

Usage:
  python -m shadowgen.gpu_guard -- python scripts/drawn_object.py --exp configs/spikes/drawn_object.yaml

For every entry of ``experiment.drafts`` (an SDXL drawing already made by scripts/drafts_v3.py):
  1. parse the drawing and take its body region (``match.parse.parse_draft``);
  2. lay the region on the paper as the shadow and build the sheet that casts it (``object3d.cutout``);
  3. pick the object prompt: CLIP (score only) ranks the team-approved ``objects`` list against the
     sheet's outline seen from the light; the best one is used, every score is recorded;
  4. train the object with score distillation from that sheet (``object3d.train.train_object``) plus
     a shadow term (soft IoU of its cast shadow with the region, weight ``shadow_fit.weight``);
  5. composite: the drawing with its body erased (``match.assemble_match``, ``assemble.erase``) over
     the object's shadow, before (the bare sheet) and after training.
Writes <paths.outputs>/<output_subdir>/<slug>/: checkpoint.pt, turntable.png, target.png,
{before,after}_{composite,lines,overlay}.png, object_choice.json, metrics.json, history.json; a
sheet.png over all entries; one manifest record per entry. Every entry is kept; nothing is selected.
The composite is seen through ``compose.camera_height_frac`` x the window side: a pinhole straight
above the window centre (``object3d.scene_layers``), so the paper, the drawing and the shadow stay
flat while the object, standing off-centre, shows its side; null gives the flat top-down view.
``experiment.compose_only: true`` reuses each entry's checkpoint.pt and redoes only steps 3 and 5.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import torch
from omegaconf import OmegaConf

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.drawing.crisp_ink import CrispInkSpec
from shadowgen.manifest import RunRecord, append_record
import torch.nn.functional as F

from shadowgen.drawing.crisp_ink import crisp_ink
from shadowgen.match.assemble_match import AssembleSpec, assemble_match, erase_body
from shadowgen.match.fit import warp_image
from shadowgen.object3d.oblique_view import ObliqueSpec, oblique_picture
from shadowgen.object3d.soft_shadow import contact_shadow, soft_shadow
from shadowgen.match.parse import ParseSpec, parse_draft
from shadowgen.metrics.clip_score import ClipScorer
from shadowgen.models.registry import load_sd2
from shadowgen.object3d import cutout, export
from shadowgen.object3d.gaussians import activate, load_checkpoint, save_checkpoint
from shadowgen.object3d.scene_layers import render_scene_layers
from shadowgen.object3d.render import RasterSettings
from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
from shadowgen.object3d.shadow_match import hard_iou, soft_iou_loss
from shadowgen.object3d.train import seed_everything, train_object
from shadowgen.report.images import load_png, save_png
from shadowgen.report.sheets import contact_sheet

SHEET_COLUMNS = ("drawing", "lines", "after (top)", "after overlay", "view", "object")


def log(msg: str) -> None:
    print(msg, flush=True)


def spec_of(cls, m: Mapping[str, Any]):
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in m.items() if k in cls.__dataclass_fields__})


def slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in text).strip("-")


def choose_object(scorer: ClipScorer, silhouette: torch.Tensor, objects: list[str], template: str) -> list[dict]:
    """Every candidate with its CLIP score against the outline, best first."""
    emb = scorer.image_embeddings([silhouette])
    text = scorer.text_embeddings([template.format(object=o) for o in objects])
    scores = (100.0 * emb @ text.T)[0].cpu()
    return sorted(({"object": o, "clip": float(s)} for o, s in zip(objects, scores)), key=lambda r: -r["clip"])


def object_spec(base: Mapping[str, Any], ex: Mapping[str, Any], lay: cutout.Layout, cspec: cutout.CutoutSpec,
                obj: str) -> dict:
    """The SDS training section for this object: base settings, overrides, prompt, bounds, camera aim."""
    spec = OmegaConf.to_container(OmegaConf.merge(OmegaConf.create(config_to_dict(base)),
                                                  OmegaConf.create(config_to_dict(ex["object_overrides"]))), resolve=True)
    spec["object"]["prompt"] = str(ex["object_prompt_template"]).format(object=obj)
    spec["object"]["subject"] = obj
    spec["bounds"] = cutout.bounds(lay, cspec, float(spec["bounds"]["outside_opacity"]), float(spec["bounds"]["max_scale"]))
    aim = [-lay.thickness / 2, 0.0, lay.height / 2]
    spec["camera"]["target"] = aim
    spec["export"]["turntable"]["target"] = aim
    return spec


def layers_on(params, lay: cutout.Layout, cv, settings: ShadowSettings, raster: RasterSettings, height_frac):
    """(shadow, object coverage, object rgb premultiplied) on the paper window ``cv``."""
    g = activate({k: v.detach() for k, v in params.items()})
    if height_frac is None:
        with torch.no_grad():
            layers = render_shadow_layers(g, lay.light, cv, settings)
        return layers.shadow[0].cpu(), layers.footprint[0].cpu(), layers.object_rgb.cpu()
    sl = render_scene_layers(g, cv, lay.light, float(height_frac) * cv.extent, settings, raster, {})
    rgba = torch.from_numpy(sl.object_rgba).float().permute(2, 0, 1) / 255
    return torch.from_numpy(sl.shadow).float() / 255, rgba[3], rgba[:3]


def up_vector(lay: cutout.Layout) -> tuple[float, float]:
    """World direction of the drawing's "up" (decreasing row)."""
    ac, ar = lay.axis
    return -ar, ac


def paper_on(draft, region, t, lay: cutout.Layout, cv, params, settings: ShadowSettings, crisp: CrispInkSpec,
             aspec: AssembleSpec, look: Mapping[str, Any]) -> torch.Tensor:
    """(3, S, S) the paper on canvas ``cv``: the erased drawing's ink under the object's soft cast shadow
    and its contact shadow (``look.soft_shadow``, ``look.contact``), no object."""
    h = draft.shape[-1]
    ink = crisp_ink(draft, crisp) > 0.5
    reg = F.interpolate(region[None, None].float(), size=(h, h), mode="nearest")[0, 0] > 0.5
    kept = ink & ~erase_body(ink, reg, aspec.boundary_band_px, aspec.feature_max_frac)
    ink_c = warp_image(kept[None].float(), t, cv.size_px)[0].clamp(0, 1)
    g = activate({k: v.detach() for k, v in params.items()})
    ss, cs = look["soft_shadow"], look["contact"]
    shadow = soft_shadow(g, lay.light, cv, settings, float(ss["spread_deg"]), int(ss["samples"]))[0].cpu()
    contact = contact_shadow(g, cv, settings, cs)[0].cpu()
    lit = (1 - (1 - aspec.shadow_gray) * shadow) * (1 - float(cs["strength"]) * contact)
    return (lit * (1 - ink_c)).expand(3, -1, -1).contiguous()


def run_entry(cfg, entry: Mapping[str, Any], sd2, scorer: ClipScorer, base: Mapping[str, Any]) -> dict:
    ex = cfg.experiment
    t0 = time.monotonic()
    seed_everything(cfg.seed)
    out = cfg.paths.outputs / ex["output_subdir"] / slug(f"{entry['subject']}-{Path(entry['draft']).stem}")
    out.mkdir(parents=True, exist_ok=True)
    draft = load_png(cfg.root / entry["draft"], 3)
    parsed = parse_draft(draft, spec_of(ParseSpec, ex["parse"]))
    if parsed.rejected:
        log(f"{entry['draft']}: rejected ({parsed.rejected})")
        return {"draft": entry["draft"], "rejected": parsed.rejected}
    region = parsed.regions[int(ex["region_index"])].mask
    cspec = cutout.CutoutSpec.from_mapping(ex["cutout"])
    lay = cutout.layout(region, cspec)

    choice = choose_object(scorer, cutout.front_silhouette(lay, region, int(ex["clip"]["silhouette_px"])),
                           [str(o) for o in ex["objects"]], str(ex["clip"]["template"]))
    obj = choice[0]["object"]
    (out / "object_choice.json").write_text(json.dumps(choice, indent=1))
    save_png(cutout.front_silhouette(lay, region, int(ex["clip"]["silhouette_px"])), out / "silhouette.png")
    log(f"{entry['subject']} {Path(entry['draft']).stem}: object = {obj} (CLIP {choice[0]['clip']:.2f}), "
        f"elevation {lay.elevation_deg:.1f}, height {lay.height:.2f}")

    spec = object_spec(base, ex, lay, cspec, obj)
    settings = ShadowSettings.from_spec(spec["export"]["shadow"])
    sf = ex["shadow_fit"]
    cv = cutout.canvas(lay, int(sf["canvas_px"]), float(sf["margin"]))
    target = cutout.target_on(lay, region.to(cfg.device), cv)
    save_png(target, out / "target.png")
    weight = float(sf["weight"])

    def shadow_loss(params, progress):
        s = render_shadow_layers(activate(params), lay.light, cv, settings).shadow
        loss = soft_iou_loss(s, target)
        return weight * loss, {"shadow_iou_loss": float(loss.detach())}

    gen = torch.Generator().manual_seed(cfg.seed)
    init = cutout.init_sheet(lay, region, cspec, gen, cfg.device)
    before = {k: v.detach().clone() for k, v in init.items()}
    if bool(ex["compose_only"]):
        params, payload = load_checkpoint(out / "checkpoint.pt", cfg.device)
        result = SimpleNamespace(params=params, iterations=int(payload["iterations"]), seconds=0.0,
                                 peak_reserved_mib=0.0, history=json.loads((out / "history.json").read_text()))
    else:
        result = train_object(spec, sd2, cfg.device, cfg.seed, log, init_params=init, extra_loss=shadow_loss)
        save_checkpoint(out / "checkpoint.pt", result.params,
                        {"config": {"experiment": spec}, "run_config": config_to_dict(cfg), "seed": cfg.seed,
                         "iterations": result.iterations, "layout": lay.__dict__, "object": obj})

    raster = RasterSettings.from_spec(spec["render"]["raster"])
    export.write_turntable_grid(activate(result.params), spec["export"]["turntable"], raster, out / "turntable.png")
    with torch.no_grad():
        ious = {tag: hard_iou(render_shadow_layers(activate(p), lay.light, cv, settings).shadow, target,
                              float(sf["iou_threshold"])) for tag, p in (("before", before), ("after", result.params))}
    big = cutout.canvas(lay, int(ex["compose"]["canvas_px"]), float(ex["compose"]["margin"]))
    t = cutout.transform(lay, region.shape[-1], big)
    crisp, aspec = spec_of(CrispInkSpec, ex["crisp_ink"]), spec_of(AssembleSpec, ex["assemble"])
    files = {"drawing": cfg.root / entry["draft"], "target on paper": out / "target.png", "object": out / "turntable.png"}
    for tag, p in (("before", before), ("after", result.params)):
        pic = assemble_match(draft, region, t, *layers_on(p, lay, big, settings, raster, ex["compose"]["camera_height_frac"]),
                             crisp, aspec)
        for kind in ("composite", "lines", "overlay"):
            files[f"{tag} {kind}"] = save_png(getattr(pic, kind), out / f"{tag}_{kind}.png")
    view = oblique_picture(activate(result.params), paper_on(draft, region, t, lay, big, result.params, settings,
                                                             crisp, aspec, ex["compose"]), big, up_vector(lay),
                           ObliqueSpec.from_mapping(ex["compose"]["oblique"]), raster, float(ex["compose"]["paper"]))
    files["view"] = save_png(view, out / "after_view.png")
    frames = export.orbit_frames(activate(result.params), spec["export"]["turntable"], raster, int(ex["clip"]["views"]))
    clip_object = float(scorer.score(frames, [spec["object"]["prompt"]]).mean())

    metrics = {"subject": entry["subject"], "draft": entry["draft"], "object": obj, "object_clip_choice": choice[0]["clip"],
               "iou_before": ious["before"], "iou_after": ious["after"], "clip_object_after": clip_object,
               "elevation_deg": lay.elevation_deg, "height": lay.height, "k": lay.k,
               "iterations": result.iterations, "train_minutes": round(result.seconds / 60, 2),
               "total_minutes": round((time.monotonic() - t0) / 60, 2),
               "peak_reserved_mib": round(result.peak_reserved_mib)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "history.json").write_text(json.dumps(result.history, indent=1))
    log(json.dumps(metrics))
    append_record(cfg.paths.manifest, RunRecord(
        stage=ex["stage"], seed=cfg.seed, config=config_to_dict(cfg),
        outputs=[str(p) for p in files.values()] + [str(out / "checkpoint.pt")], metrics=metrics,
        runtime_s=result.seconds, peak_vram_mib=result.peak_reserved_mib,
        notes="object prompt chosen by CLIP from the team list; every entry kept, no selection"))
    return {**metrics, "files": {k: str(v) for k, v in files.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    base = OmegaConf.to_container(OmegaConf.load(cfg.root / ex["object_config"]), resolve=True)["experiment"]
    sd2 = None if bool(ex["compose_only"]) else load_sd2(cfg)
    scorer = ClipScorer(ex["clip"]["model"], ex["clip"]["pretrained"], cfg.device, None)
    done = [run_entry(cfg, e, sd2, scorer, base) for e in ex["drafts"]]
    rows = [d for d in done if "files" in d]
    if rows:
        grid = [[Path(d["files"][k]) for k in ("drawing", "after lines", "after composite", "after overlay", "view",
                                                 "object")] for d in rows]
        labels = [f"{d['subject']} / {d['object']}  IoU {d['iou_before']:.2f}->{d['iou_after']:.2f}" for d in rows]
        sheet = cfg.paths.outputs / ex["output_subdir"] / "sheet.png"
        contact_sheet(grid, labels, list(SHEET_COLUMNS), "drawing first, object made for its shadow",
                      int(ex["report"]["thumb_px"])).save(sheet)
        log(f"sheet -> {sheet}")


if __name__ == "__main__":
    main()
