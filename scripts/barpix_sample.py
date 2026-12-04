"""Draw bar pictures with the trained bar-picture module from portraits SDXL generated.

  python -m shadowgen.gpu_guard -- python scripts/barpix_sample.py --exp configs/stripes/barpix.yaml

Each ``apply.faces`` entry is an SDXL output (prompt only, see configs/stripes/faces*.yaml). It is prepared
like a training photo (``stripes.faces.prepared_colour``) and the module (``shadowink.cond_unet`` on SD2 base,
checkpoint of ``scripts/barpix_train.py``) draws the bar picture; no rule draws it. Writes
<outputs>/<apply.output_subdir>/<name>/s<seed>.png (resized to ``apply.out_px``; resize is the only
post-processing unless ``apply.correct`` is set), rule.png (the line halftone of the same portrait, for comparison only), sheet.png
(cols = portrait | rule | model seeds) and one manifest record per picture. People judge.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.models.registry import load_sd2
from shadowgen.shadowink import cond_unet, diffusion
from shadowgen.stripes.autocrop import view_of
from shadowgen.stripes.barpairs import pair, style_from
from shadowgen.stripes.wavebands import FAMILIES, RED_FREE, constrain, violations

LABEL_H = 18


def kept(img: Image.Image, family, pure: bool) -> Image.Image:
    """Push a resized picture back into its stroke family (resizing rings at edges and brings the colour back).

    ``family`` None = leave as is.
    """
    if family is None:
        return img
    sized = np.asarray(img.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0
    return Image.fromarray((constrain(sized, family, pure).transpose(1, 2, 0) * 255).round().astype(np.uint8))


def to_pil(a, px: int) -> Image.Image:
    a = a.detach().float().cpu().numpy() if isinstance(a, torch.Tensor) else a
    return Image.fromarray((np.clip(a, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, ap = cfg.experiment, cfg.experiment["apply"]
    out = cfg.paths.outputs / ap["output_subdir"]
    size, layout = int(ex["size"]), style_from(ex)
    seeds, out_px, v = [int(s) for s in ap["seeds"]], int(ap["out_px"]), int(ap["thumb_px"])

    bundle = load_sd2(cfg)
    unet = bundle.unet
    cond_unet.build(unet, cond_unet.ModelSpec.from_mapping(ex["model"]))
    cond_unet.load(unet, cfg.paths.outputs / ex["output_subdir"] / "checkpoint.safetensors")
    unet.eval()
    schedule = diffusion.Schedule(bundle.scheduler_config, cfg.device)
    prompt = str(ex["prompt"])
    prompts = [prompt.format(colours=f.colours) for f in FAMILIES] if "{colours}" in prompt else [prompt]
    null_text, texts = diffusion.encode_text(bundle, [""]), diffusion.encode_text(bundle, prompts)
    project = bool(ap.get("project", False)) and "waveform" in ex      # measure the share outside the stroke family
    # apply.correct: also push the saved pictures into their family by code. Off unless asked: the course allows
    # only basic post-processing (crop, resize), so the pictures we show are the module's own output.
    correct = project and bool(ap.get("correct", False))
    spec = diffusion.SampleSpec.from_mapping(dict(ex["sample"], **dict(ap.get("sample", {}))))
    snapshot = config_to_dict(cfg)

    only = [str(n) for n in ap.get("only", [])]          # apply.only: draw just these apply.faces names
    names = [n for n in ap["faces"] if not only or n in only]
    sheet = Image.new("RGB", ((2 + len(seeds)) * v, len(names) * (v + LABEL_H)), "white")
    d = ImageDraw.Draw(sheet)
    for r, name in enumerate(names):
        src = ap["faces"][name]                 # a path, or {path, box: [left, top, right, bottom], cast, crop}
        src = {"path": src} if isinstance(src, str) else dict(src)
        view = view_of(cfg.paths.outputs.parent / src["path"], size, ex["tone"], src, ap)  # light and cut, by code
        cast, region, box = view.cast, view.region, view.box
        if src.get("cast") == "auto":
            print(f"{name}: subject {FAMILIES[cast[2]].subject}, strokes {FAMILIES[cast[2]].colours}, "
                  f"light {[round(float(v), 2) for v in cast[0]]} amount {cast[1]:.2f}, cut {box}", flush=True)
        family = RED_FREE if cast is None else cast[2]
        text = texts[family % len(prompts)][None]
        condition, rule = pair(cfg.paths.outputs.parent / src["path"], size, ex["tone"], layout, box=box, cast=cast)
        (out / name).mkdir(parents=True, exist_ok=True)
        keep = family if correct else None
        kept(to_pil(rule, out_px), keep, layout.pure).save(out / name / "rule.png")
        cond_lat = diffusion.encode_image(bundle.vae, torch.from_numpy(condition)[None].to(cfg.device))
        margin = float(ap["violation_margin"]) if project else 0.0

        def outside(pic) -> dict:               # share showing the subject's colour: whole picture, and inside the subject
            got = {"picture": violations(pic, family, margin)}
            if region is not None:
                got["subject"] = violations(pic, family, margin, where=region)
            return got

        floor = {}
        if project:                             # what the VAE alone does to the rule picture: the model cannot beat it
            back = diffusion.decode_image(bundle.vae, diffusion.encode_image(
                bundle.vae, torch.from_numpy(rule)[None].to(cfg.device)))[0].float().cpu().numpy()
            floor = {"subject_share": 0.0 if region is None else float(region.mean()),
                     "rule_outside": outside(rule), "vae_outside": outside(back)}
            print(f"{name}: subject region {floor['subject_share']:.3f} of the picture; subject colour in "
                  f"rule {floor['rule_outside']}, rule through the VAE alone {floor['vae_outside']}", flush=True)
        y = r * (v + LABEL_H)
        d.text((4, y + 2), f"{name}: portrait | rule | model seeds {seeds}", fill="black")
        sheet.paste(kept(to_pil(condition, v), keep, layout.pure), (0, y + LABEL_H))
        sheet.paste(kept(to_pil(rule, v), keep, layout.pure), (v, y + LABEL_H))
        for j, seed in enumerate(seeds):
            t0 = time.monotonic()
            lat = diffusion.sample(unet, schedule, cond_lat, text, null_text, spec,
                                   torch.Generator(device=cfg.device).manual_seed(seed))
            drawn = diffusion.decode_image(bundle.vae, lat)[0].float().cpu().numpy()
            scores = {}
            if project:                         # automatic, in code: no pixel may show the subject's own colour
                scores = dict(floor, model_outside_before=outside(drawn))
                print(f"{name} s{seed}: subject colour before projection {scores['model_outside_before']}", flush=True)
            if correct:                         # the module's own output, before the code pushes it into its family
                to_pil(drawn, out_px).save(out / name / f"s{seed}_model_only.png")
            img = kept(to_pil(drawn, out_px), keep, layout.pure)
            path = out / name / f"s{seed}.png"
            img.save(path)
            sheet.paste(kept(img.resize((v, v), Image.LANCZOS), keep, layout.pure), ((2 + j) * v, y + LABEL_H))
            append_record(cfg.paths.manifest, RunRecord(
                ap["stage"], seed, {"run": snapshot, "face": name, "family": FAMILIES[family].subject},
                [str(path)], scores,
                runtime_s=time.monotonic() - t0, notes="bar picture drawn by the team-trained module; people judge"))
            print(f"{name} s{seed}", flush=True)
    sheet.save(out / "sheet.png")
    print("sheet:", out / "sheet.png", flush=True)


if __name__ == "__main__":
    main()
