"""Branch the same primary-color traces into a generated near-view contour."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, shift

from encode import BANDS, HEIGHT, PALETTE, PITCH, WIDTH, layout, raster
from compare import read, thumbnail, values
from transport import take_weighted

AMOUNTS = (0.28, 0.45, 0.64, 0.84)
OFFSETS = (0.0, 2.7, -2.7, 4.3)


def guide(design):
    gray = values(design.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
    gray = gaussian_filter(gray, 1.2)
    edge = (gray - gaussian_filter(gray, 7.0)).clip(0)
    useful = ((edge - 0.035) * 4.6).clip(0, 1)
    return np.stack([
        shift(useful, (0, dx), order=1, mode="nearest").reshape(HEIGHT, BANDS, PITCH)
        for dx in OFFSETS
    ], axis=2).astype(np.float64)


def branch(data, score, amount):
    starts, ends, widths, _, goal, _ = data
    portion = score[..., 0, :].max(axis=-1) * amount
    transfer = widths * portion[..., None]
    original = raster(starts, ends)
    room = (1 - original.max(axis=3)).clip(0, 1)
    additions = np.zeros_like(original)
    drawn = np.zeros_like(transfer)
    for color in range(4):
        weights = score[..., color, :]
        available = np.minimum(weights * 128, room)
        desired = np.minimum(transfer[..., color:color+1], available.sum(axis=2, keepdims=True) * 0.96)
        placed = take_weighted(desired, weights, room)
        additions += placed[..., None] * PALETTE[color]
        room = (room - placed).clip(0,1)
        drawn[..., color] = desired[..., 0]

    main = raster(starts + drawn * .5, ends - drawn * .5)
    raw = main + additions
    error = np.abs(raw.mean(axis=2) - goal).max()
    if raw.max() > 1 + 1e-8 or error > 1e-8:
        raise RuntimeError(f"RGB integral or range failed: {error}, maximum {raw.max()}")
    return Image.fromarray(np.rint(raw.reshape(HEIGHT,WIDTH,3).clip(0,1)*255).astype(np.uint8)), float(drawn.sum()/widths.sum())


def main(source, output, motifs):
    output.mkdir(parents=True, exist_ok=True)
    data = layout(source)
    reference = thumbnail(data[-1], 80)
    original = values(reference)
    blurred = values(reference.filter(ImageFilter.GaussianBlur(2)))
    font = ImageFont.truetype("segoeui.ttf", 16)
    metrics = {}
    for path in motifs:
        target = output / path.stem
        target.mkdir(exist_ok=True)
        weights = guide(read(path))
        sheet = Image.new("RGB", (250*len(AMOUNTS), 570), "#141417")
        draw = ImageDraw.Draw(sheet)
        records = {}
        for index, amount in enumerate(AMOUNTS):
            picture, fraction = branch(data, weights, amount)
            key = f"branch-{int(amount*100)}"
            picture.save(target / f"{key}.png")
            small = thumbnail(picture, 80)
            records[key] = dict(actual_transferred=fraction, small_mae=float(np.abs(values(small)-original).mean()),
                                blurred_small_mae=float(np.abs(values(small.filter(ImageFilter.GaussianBlur(2)))-blurred).mean()))
            x = index*250
            draw.text((x+12, 14), key, font=font, fill="white")
            sheet.paste(small, (x+85, 44))
            sheet.paste(thumbnail(picture,240), (x+5,188))
        sheet.save(target / "compare.png")
        metrics[path.stem] = records
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("motifs", type=Path, nargs="+")
    args = parser.parse_args()
    main(args.source, args.output, args.motifs)
