"""Compare SDXL-made stripe pictures with the rule (line halftone of the same face, same stripe count).

  python scripts/stripe_compare.py --exp configs/stripes/bars_ai.yaml

For every scene of the experiment the rule picture is made by ``stripes.bars.colour_bar_layout`` with the scene's
stripe count. Scores, each a correlation with the face blurred the same way: ``small`` = the picture shrunk to
``compare.small_px``; ``contour`` = how much the face's outlines are drawn into the full-size picture; ``gap`` = small - contour
(high: seen when shrunk, not when enlarged). Writes compare.tsv and compare.png (rows = whole | 1:1 crop |
shrunk). CPU only. People judge.
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.stripes.bars import BarLayoutSpec, colour_bar_layout
from shadowgen.stripes.faces import prepared_colour
from shadowgen.stripes.solve import views

LABEL_H, PAD = 18, 6


def corr(u: np.ndarray, v: np.ndarray) -> float:
    u, v = u.ravel() - u.mean(), v.ravel() - v.mean()
    return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


def scores(pic: np.ndarray, face: np.ndarray, small_sigma: float, eye_sigma: float) -> tuple[float, float]:
    """(small, contour) for a colour picture (H, W, 3) against the colour face (3, H, W). small: the shrunk
    picture vs the shrunk face, all three colour channels together (wrong colours lower it). contour: at full
    size, where the brightness changes from row to row (stripes alone never do) vs where the face's does;
    high = the face's outlines are drawn into the picture and show when it is enlarged."""
    def shrunk(chans):
        return np.stack([views(ch, 1, small_sigma)[2] for ch in chans])

    def rows_change(a):
        return views(np.abs(np.diff(views(a, 1, eye_sigma)[2], axis=0, append=0.0)), 1, 2 * eye_sigma)[2]
    return (corr(shrunk(pic.transpose(2, 0, 1)), shrunk(face)),
            corr(rows_change(pic.mean(2)), rows_change(face.mean(0))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    cmp_cfg = ex["compare"]
    out = cfg.paths.outputs / ex["output_subdir"]
    n = int(cfg.models.sdxl.resolution)
    small_px, crop, view = int(cmp_cfg["small_px"]), int(cmp_cfg["crop_px"]), int(cmp_cfg["view_px"])
    small_sigma, eye_sigma = n / small_px / 2.0, float(ex["eval"]["sigma"])
    colour = prepared_colour(cfg.paths.outputs.parent / ex["face"], n, ex["tone"])

    cols = []                                             # (label, rgb picture (H, W, 3))
    for name, over in ex["scenes"].items():
        st = dict(ex["sample"], **dict(over or {}))
        spec = BarLayoutSpec.from_mapping(dict(cmp_cfg["rule_layout"], count=int(st["stripes"]["count"])))
        cols.append((f"rule n{spec.count}", colour_bar_layout(colour, spec).transpose(1, 2, 0).astype(np.float64)))
        for s in ex["seeds"]:
            p = out / name / f"s{int(s)}.png"
            if p.exists():
                cols.append((f"{name} s{int(s)}", np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0))

    sheet = Image.new("RGB", (PAD + len(cols) * (view + PAD), PAD + LABEL_H * 2 + 2 * (view + PAD) + small_px + PAD),
                      "white")
    d = ImageDraw.Draw(sheet)
    with open(out / "compare.tsv", "w") as fh:
        fh.write("picture\tsmall\tcontour\tgap\n")
        for i, (label, c) in enumerate(cols):
            sm, lg = scores(c, colour, small_sigma, eye_sigma)
            fh.write(f"{label}\t{sm:.4f}\t{lg:.4f}\t{sm - lg:.4f}\n")
            im = Image.fromarray((np.clip(c, 0, 1) * 255).astype(np.uint8))
            x, o = PAD + i * (view + PAD), (n - crop) // 2
            d.text((x, PAD), label, fill="black")
            d.text((x, PAD + LABEL_H), f"small {sm:.2f} contour {lg:.2f}", fill="black")
            y = PAD + 2 * LABEL_H
            sheet.paste(im.resize((view, view), Image.LANCZOS), (x, y))
            sheet.paste(im.crop((o, o, o + crop, o + crop)).resize((view, view), Image.LANCZOS), (x, y + view + PAD))
            sheet.paste(im.resize((small_px, small_px), Image.LANCZOS), (x, y + 2 * (view + PAD)))
    sheet.save(out / "compare.png")
    print(out / "compare.png")


if __name__ == "__main__":
    main()
