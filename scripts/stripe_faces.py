"""Generate front-facing portraits from prompts only (SDXL base) for the stripe illusion; one sheet for review.

  python -m shadowgen.gpu_guard -- python scripts/stripe_faces.py --exp configs/stripes/faces.yaml

Writes <outputs>/<output_subdir>/<face>/s<seed>.png, sheet.png (rows = faces, cols = seeds) and a manifest
record per new picture. No photo is used as input or reference; people judge the likeness.
"""
from __future__ import annotations

import argparse
import time

import torch
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png

LABEL_H, PAD = 20, 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    out = cfg.paths.outputs / ex["output_subdir"]
    seeds = [int(s) for s in ex["seeds"]]
    jobs = [(f, s) for f in ex["faces"] for s in seeds if not (out / f / f"s{s}.png").exists()]
    if jobs:
        from shadowgen.drawing.sdxl import SDXLAdapter
        from shadowgen.models.registry import load_sdxl
        from shadowgen.soldier.sampler import RegionSampleSpec, ScenePrompts, sample_regions

        sdxl = SDXLAdapter(load_sdxl(cfg), int(cfg.models.sdxl.resolution))
        spec = RegionSampleSpec.from_mapping(ex["sample"])
        lora = ex.get("lora")                # optional team-trained adapter (e.g. configs/stripes/barface_lora.yaml)
        if lora:
            from shadowgen.soldier.lora_train import apply_lora
            state = torch.load(cfg.paths.outputs / lora["path"], map_location="cpu")
            apply_lora(sdxl.b.unet, state, int(lora["rank"]), float(lora["alpha"]), tuple(lora["targets"]),
                       float(lora.get("scale", 1.0)))
        snapshot = config_to_dict(cfg)
        for face, seed in jobs:
            prompt = str(ex["faces"][face]["prompt"])
            t0 = time.monotonic()
            img = sample_regions(sdxl, [], ScenePrompts(prompt, prompt, str(ex["negative"])), spec,
                                 torch.Generator().manual_seed(seed))
            path = out / face / f"s{seed}.png"
            save_png(img.cpu(), path)
            append_record(cfg.paths.manifest, RunRecord(ex["stage"], seed, {"run": snapshot, "face": face},
                                                        [str(path)], {}, runtime_s=time.monotonic() - t0,
                                                        notes="portrait from prompt only; people judge"))
            print(f"{face} s{seed}", flush=True)

    v = int(ex["view_px"])
    faces = list(ex["faces"])
    sheet = Image.new("RGB", (PAD + len(seeds) * (v + PAD), PAD + len(faces) * (LABEL_H + v + PAD)), "white")
    d = ImageDraw.Draw(sheet)
    for i, f in enumerate(faces):
        y = PAD + i * (LABEL_H + v + PAD)
        d.text((PAD, y + 4), f, fill="black")
        for j, s in enumerate(seeds):
            sheet.paste(Image.open(out / f / f"s{s}.png").convert("RGB").resize((v, v)), (PAD + j * (v + PAD), y + LABEL_H))
    sheet.save(out / "sheet.png")
    print(f"sheet: {out / 'sheet.png'}")


if __name__ == "__main__":
    main()
