"""Preserve the viewing-scale color while redistributing luminance within each microtile."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "35-controlled-illusion"))
from compare import read, thumbnail, values

FLOORS = (0.025, 0.05, 0.08, 0.12, 0.18)
TILE = 12


def to_cells(plane, size):
    h, w = plane.shape
    return plane.reshape(h//size, size, w//size, size).transpose(0, 2, 1, 3)


def from_cells(cells):
    h, w, sh, sw = cells.shape
    return cells.transpose(0, 2, 1, 3).reshape(h*sh, w*sw)


def tone_field(image, size, style):
    pixels = values(image.convert("L").resize(size, Image.Resampling.LANCZOS))
    base = gaussian_filter(pixels, 1.0)
    if style == "edge":
        return ((base - gaussian_filter(base, 8) - 0.022) * 3.8).clip(0, 1)
    return ((base - 0.46) * 2.2).clip(0, 1)


def allocate(reserve, design, style, level, tile=TILE):
    h, w, _ = reserve.shape
    cap = 1 - reserve.max(axis=2)
    scores = np.exp(5.5 * tone_field(design, (w,h), style)).astype(np.float32)
    scores = to_cells(scores, tile)
    available = to_cells(cap, tile)
    # Every output tile gets the same amount of additional achromatic light.
    mass = available.sum(axis=(2, 3), keepdims=True) * level
    lo, hi = np.zeros_like(mass), np.ones_like(mass)
    for _ in range(19):
        step = (lo + hi) * .5
        proposed = np.minimum(scores * step, available)
        enough = proposed.sum(axis=(2,3), keepdims=True) >= mass
        hi = np.where(enough, step, hi)
        lo = np.where(enough, lo, step)
    local = np.minimum(scores * hi, available)
    local *= mass / local.sum(axis=(2,3), keepdims=True).clip(1e-12)
    if np.abs(local.sum(axis=(2,3), keepdims=True) - mass).max() > 1e-4:
        raise RuntimeError("Tile energy changed")
    return from_cells(local)


def main(reference, output, designs):
    output.mkdir(parents=True, exist_ok=True)
    original = read(reference)
    rgb = values(original)
    font = ImageFont.truetype("segoeui.ttf", 16)
    records = {}
    for path in designs:
        design = read(path)
        out = output / path.stem
        out.mkdir(exist_ok=True)
        records[path.stem] = {}
        for style in ("tone", "edge"):
            sheet = Image.new("RGB", (240*len(FLOORS), 557), "#141417")
            draw = ImageDraw.Draw(sheet)
            for i, ratio in enumerate(FLOORS):
                reserve = rgb * (1-ratio)
                white = allocate(reserve, design, style, ratio)
                image = Image.fromarray(np.rint((reserve+white[...,None]).clip(0,1)*255).astype(np.uint8))
                neutral = Image.fromarray(np.rint((reserve+(1-reserve.max(axis=2))[...,None]*ratio)*255).astype(np.uint8))
                key = f"{style}-{ratio:.3f}"
                image.save(out / f"{key}.png")
                x = i*240
                draw.text((x+15, 11), key, font=font, fill="white")
                sheet.paste(thumbnail(image, 80), (x+80, 38))
                sheet.paste(thumbnail(image, 220), (x+10, 185))
                records[path.stem][key] = {
                    width: dict(
                        original_mae=float(np.abs(values(thumbnail(image,width))-values(thumbnail(original,width))).mean()),
                        neutral_mae=float(np.abs(values(thumbnail(image,width))-values(thumbnail(neutral,width))).mean()),
                    ) for width in (80, 140, 480)
                }
            sheet.save(out / f"compare-{style}.png")
    (output / "metrics.json").write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("designs", type=Path, nargs="+")
    args = parser.parse_args()
    main(args.reference, args.output, args.designs)
