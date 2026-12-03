"""Draw bar pictures with the trained bar-picture module from portraits SDXL generated.

  python -m shadowgen.gpu_guard -- python scripts/barpix_sample.py --exp configs/stripes/barpix.yaml

Each ``apply.faces`` entry is an SDXL output (prompt only, see configs/stripes/faces*.yaml). It is prepared
like a training photo (``stripes.faces.prepared_colour``) and the module (``shadowink.cond_unet`` on SD2 base,
checkpoint of ``scripts/barpix_train.py``) draws the bar picture; no rule draws it. Writes
<outputs>/<apply.output_subdir>/<name>/s<seed>.png (resized to ``apply.out_px``; resize is the only
post-processing), rule.png (the line halftone of the same portrait, for comparison only), sheet.png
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
from shadowgen.stripes.autocast import AutoCastSpec, auto_cast
from shadowgen.stripes.barpairs import pair, style_from
from shadowgen.stripes.faces import prepared_colour

LABEL_H = 18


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
    null_text, text = diffusion.encode_text(bundle, [""]), diffusion.encode_text(bundle, [str(ex["prompt"])])
    spec = diffusion.SampleSpec.from_mapping(dict(ex["sample"], **dict(ap.get("sample", {}))))
    snapshot = config_to_dict(cfg)

    names = list(ap["faces"])
    sheet = Image.new("RGB", ((2 + len(seeds)) * v, len(names) * (v + LABEL_H)), "white")
    d = ImageDraw.Draw(sheet)
    for r, name in enumerate(names):
        src = ap["faces"][name]                 # a path, or {path, box: [left, top, right, bottom], cast}
        src = {"path": src} if isinstance(src, str) else dict(src)
        cast = src.get("cast")                  # {colour, amount}, or "auto": chosen from the picture by code
        if cast == "auto":
            plain = prepared_colour(cfg.paths.outputs.parent / src["path"], size, ex["tone"], src.get("box"))
            cast = auto_cast(plain, AutoCastSpec.from_mapping(ap["auto_cast"]))
            print(f"{name}: light {[round(float(v), 2) for v in cast[0]]} amount {cast[1]:.2f}", flush=True)
        elif cast is not None:
            cast = (np.array(cast["colour"], dtype=np.float32), float(cast["amount"]))
        condition, rule = pair(cfg.paths.outputs.parent / src["path"], size, ex["tone"], layout, box=src.get("box"),
                               cast=cast)
        (out / name).mkdir(parents=True, exist_ok=True)
        to_pil(rule, out_px).save(out / name / "rule.png")
        cond_lat = diffusion.encode_image(bundle.vae, torch.from_numpy(condition)[None].to(cfg.device))
        y = r * (v + LABEL_H)
        d.text((4, y + 2), f"{name}: portrait | rule | model seeds {seeds}", fill="black")
        sheet.paste(to_pil(condition, v), (0, y + LABEL_H))
        sheet.paste(to_pil(rule, v), (v, y + LABEL_H))
        for j, seed in enumerate(seeds):
            t0 = time.monotonic()
            lat = diffusion.sample(unet, schedule, cond_lat, text, null_text, spec,
                                   torch.Generator(device=cfg.device).manual_seed(seed))
            img = to_pil(diffusion.decode_image(bundle.vae, lat)[0], out_px)
            path = out / name / f"s{seed}.png"
            img.save(path)
            sheet.paste(img.resize((v, v), Image.LANCZOS), ((2 + j) * v, y + LABEL_H))
            append_record(cfg.paths.manifest, RunRecord(
                ap["stage"], seed, {"run": snapshot, "face": name}, [str(path)], {},
                runtime_s=time.monotonic() - t0, notes="bar picture drawn by the team-trained module; people judge"))
            print(f"{name} s{seed}", flush=True)
    sheet.save(out / "sheet.png")
    print("sheet:", out / "sheet.png", flush=True)


if __name__ == "__main__":
    main()
