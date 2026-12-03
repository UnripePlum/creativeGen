"""Encode face A (vertical stripes) and face B (horizontal stripes) into one stripe picture, for every
period x bar-width range x combine-mode in the config, ranked by the separation score, plus simulated shake (x blur) and nod (y blur) views for review.

  python scripts/stripe_encode.py --exp configs/stripes/encode.yaml

Writes metrics.tsv (all settings, best first), the top_k pictures and sheet.png (rows = top settings,
cols = picture | shake | nod | A | B). CPU only; the faces are SDXL outputs named in the config.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

import itertools

from shadowgen.stripes.encode import (align, combine, directional_blur, horizontal_stripes, separation, tone,
                                    vertical_stripes)

LABEL_H, PAD = 20, 8


def load_gray(path: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0


def to_img(a: np.ndarray, view: int) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((view, view), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, required=True)
    cfg = OmegaConf.to_container(OmegaConf.load(ap.parse_args().exp), resolve=True)["experiment"]
    root = Path(__file__).resolve().parent.parent
    out = root / "outputs" / cfg["output_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    n = int(cfg["size"])
    t = cfg["tone"]
    def face(key):
        g = load_gray(root / cfg[key], n)
        if cfg.get("align"):
            al = cfg["align"]
            g = align(g, n, al["top_frac"], al["width_frac"], al["backdrop"])
        return tone(g, t["lo_pct"], t["hi_pct"], t["gamma"])

    a, b = face("face_a"), face("face_b")
    v_px = int(cfg["view_px"])
    results = []
    for period, lo, hi, mode in itertools.product(cfg["periods"], cfg["min_fracs"], cfg["max_fracs"], cfg["modes"]):
        pic = combine(vertical_stripes(a, int(period), lo, hi), horizontal_stripes(b, int(period), lo, hi), mode)
        blur = int(round(float(cfg["blur_periods"]) * int(period)))
        results.append(({"period": int(period), "min_frac": lo, "max_frac": hi, "mode": mode, "blur": blur},
                        separation(pic, a, b, blur), pic))
    results.sort(key=lambda r: -r[1]["sep"])
    with open(out / "metrics.tsv", "w") as fh:
        keys = list(results[0][0]) + list(results[0][1])
        fh.write("\t".join(keys) + "\n")
        for setting, m, _ in results:
            fh.write("\t".join(str(v if not isinstance(v, float) else round(v, 4))
                                for v in [*setting.values(), *m.values()]) + "\n")
    rows = []
    for setting, m, pic in results[: int(cfg["top_k"])]:
        name = "p{period}_lo{min_frac}_hi{max_frac}_{mode}".format(**setting)
        to_img(pic, n).save(out / f"{name}.png")
        blur = setting["blur"]
        cells = [pic, directional_blur(pic, 1, blur), directional_blur(pic, 0, blur), a, b]
        rows.append((f"{name}  sep {m['sep']:.3f}  |  shake  |  nod  |  A  |  B", [to_img(c, v_px) for c in cells]))
    sheet = Image.new("RGB", (PAD + 5 * (v_px + PAD), PAD + len(rows) * (LABEL_H + v_px + PAD)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, ims) in enumerate(rows):
        y = PAD + i * (LABEL_H + v_px + PAD)
        d.text((PAD, y + 4), label, fill="black")
        for j, im in enumerate(ims):
            sheet.paste(im, (PAD + j * (v_px + PAD), y + LABEL_H))
    sheet.save(out / "sheet.png")
    print(out / "sheet.png")


if __name__ == "__main__":
    main()
