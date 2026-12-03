"""SDXL draws the two-face picture directly (directional factorized diffusion), for every seed x setting.

  python -m shadowgen.gpu_guard -- python scripts/stripe_diffuse.py --exp configs/stripes/diffuse.yaml

Writes <output_subdir>/<setting>/s<seed>.png, sheet.png (rows = setting x seed; cols = picture | simulated shake |
nod | still) and one manifest record per picture. Pictures that already exist are not regenerated. People judge.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png
from shadowgen.stripes.solve import views

LABEL_H, PAD = 20, 8


def gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0


def to_img(a: np.ndarray, view: int) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((view, view), Image.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    out = cfg.paths.outputs / ex["output_subdir"]
    settings = {name: dict(ex["sample"], **dict(over or {})) for name, over in ex["settings"].items()}
    jobs = [(name, int(s)) for name in settings for s in ex["seeds"] if not (out / name / f"s{int(s)}.png").exists()]
    if jobs:
        from shadowgen.drawing.sdxl import SDXLAdapter
        from shadowgen.models.registry import load_sdxl
        from shadowgen.stripes.factor import FactorSampleSpec, sample_factor

        sdxl = SDXLAdapter(load_sdxl(cfg), int(cfg.models.sdxl.resolution))
        snapshot = config_to_dict(cfg)
        prompts = {k: str(v) for k, v in ex["prompts"].items()}
        for name, seed in jobs:
            t0 = time.monotonic()
            if str(ex.get("mode", "latent")) == "pixel":      # split on decoded pictures (stripes.factor_pixel)
                from shadowgen.stripes.factor_pixel import PixelFactorSpec, sample_factor_pixel
                img = sample_factor_pixel(sdxl, prompts, str(ex["negative"]),
                                          PixelFactorSpec.from_mapping(settings[name]), torch.Generator().manual_seed(seed))
            else:
                img = sample_factor(sdxl, prompts, str(ex["negative"]),
                                    FactorSampleSpec.from_mapping(settings[name]), torch.Generator().manual_seed(seed))
            path = save_png(img.cpu(), out / name / f"s{seed}.png")
            dt = time.monotonic() - t0
            append_record(cfg.paths.manifest, RunRecord(ex["stage"], seed, {"run": snapshot, "setting": name},
                                                        [str(path)], {}, runtime_s=dt,
                                                        notes="stripe factor diffusion; people judge"))
            print(f"{name} s{seed}: {dt:.0f}s", flush=True)

    v_px, ev = int(ex["view_px"]), ex["eval"]
    rows = []
    for name in settings:
        for s in ex["seeds"]:
            p = out / name / f"s{int(s)}.png"
            if p.exists():
                g = gray(p)
                rows.append((f"{name} s{int(s)}  |  shake  |  nod  |  still (eye blur)",
                             [g, *views(g, int(ev["length"]), float(ev["sigma"]))]))
    sheet = Image.new("RGB", (PAD + 4 * (v_px + PAD), PAD + len(rows) * (LABEL_H + v_px + PAD)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, ims) in enumerate(rows):
        y = PAD + i * (LABEL_H + v_px + PAD)
        d.text((PAD, y + 4), label, fill="black")
        for j, c in enumerate(ims):
            sheet.paste(to_img(c, v_px), (PAD + j * (v_px + PAD), y + LABEL_H))
    sheet.save(out / "sheet.png")
    print(out / "sheet.png")


if __name__ == "__main__":
    main()
