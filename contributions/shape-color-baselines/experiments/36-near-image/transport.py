"""Reassign a bounded portion of each white stripe to an SDXL-generated shape."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

from encode import BANDS, HEIGHT, PITCH, WIDTH, layout, raster
from compare import read, thumbnail, values

FRACTIONS = (0.22, 0.45, 0.70, 0.90)


def candidate_weights(design, style):
    resized = design.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    gray = gaussian_filter(values(resized), 1.5)
    if style == "edge":
        signal = (gray - gaussian_filter(gray, 8)).clip(0)
        normalized = ((signal - 0.04) / 0.23).clip(0, 1)
    else:
        # White contours carry the shape and low contrast background pays no budget.
        normalized = ((gray - 0.4) / 0.53).clip(0, 1)
    return normalized.reshape(HEIGHT, BANDS, PITCH).astype(np.float64)


def take_weighted(amount, scores, capacity):
    """Water-fill an exact per-row target without clipping the brightness."""
    available = np.where(scores > 0, capacity, 0)
    low = np.zeros_like(amount)
    high = np.full_like(amount, 128.0)
    for _ in range(20):
        mid = (low + high) * 0.5
        placed = np.minimum(mid * scores, available)
        filled = placed.sum(axis=2, keepdims=True) >= amount
        high = np.where(filled, mid, high)
        low = np.where(filled, low, mid)
    result = np.minimum(high * scores, available)
    # The final correction removes the bounded bisection residue.
    return result * (amount / result.sum(axis=2, keepdims=True).clip(1e-12))


def move_white(data, weights, fraction):
    starts, ends, widths, _, budget, _ = data
    original = raster(starts, ends)
    room = (1 - original.max(axis=3)).clip(0, 1)
    mask = np.where(room > 0.8, weights, 0)
    usable = np.minimum(mask * 128, room)
    amount = np.minimum(widths[..., :1] * fraction, usable.sum(axis=2, keepdims=True) * 0.96)
    inset_start, inset_end = starts.copy(), ends.copy()
    inset_start[..., 0] += amount[..., 0] * 0.5
    inset_end[..., 0] -= amount[..., 0] * 0.5
    reduced = raster(inset_start, inset_end)
    dispatched = take_weighted(amount, mask, room)
    pixels = reduced + dispatched[..., None]
    error = np.abs(pixels.mean(axis=2) - budget).max()
    if pixels.max() > 1 + 1e-8 or error > 1e-8:
        raise RuntimeError(f"White transport did not conserve color: {error}")
    transported_fraction = amount.sum() / widths[..., 0].sum()
    image = Image.fromarray(np.rint(pixels.reshape(HEIGHT, WIDTH, 3).clip(0, 1) * 255).astype(np.uint8))
    return image, float(transported_fraction)


def main(source, images, output):
    output.mkdir(parents=True, exist_ok=True)
    data = layout(source)
    original = thumbnail(data[-1], 80)
    blur = values(original.filter(ImageFilter.GaussianBlur(2)))
    metrics = {}
    font = ImageFont.truetype("segoeui.ttf", 15)
    for path in images:
        design = read(path)
        target = output / path.stem
        target.mkdir(exist_ok=True)
        records = {}
        for style in ("tone", "edge"):
            weights = candidate_weights(design, style)
            sheet = Image.new("RGB", (250 * len(FRACTIONS), 579), "#111215")
            draw = ImageDraw.Draw(sheet)
            for index, fraction in enumerate(FRACTIONS):
                art, moved = move_white(data, weights, fraction)
                filename = f"{style}-{round(fraction*100)}"
                art.save(target / f"{filename}.png")
                small = thumbnail(art, 80)
                records[filename] = dict(allocated_white=moved, small_mae=float(np.abs(values(small)-values(original)).mean()),
                                         blurred_small_mae=float(np.abs(values(small.filter(ImageFilter.GaussianBlur(2))) - blur).mean()))
                x = index * 250
                draw.text((x+15, 14), filename, font=font, fill="white")
                sheet.paste(small, (x+85, 45))
                sheet.paste(thumbnail(art, 240), (x+5, 185))
            sheet.save(target / f"compare-{style}.png")
        metrics[path.stem] = records
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("motifs", nargs="+", type=Path)
    args = parser.parse_args()
    main(args.source, args.motifs, args.output)
