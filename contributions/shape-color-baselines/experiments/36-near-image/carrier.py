"""Pack a close-view image into the fine contrast between the twelve main traces."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "35-controlled-illusion"))
from compare import read, thumbnail, values

VARIANTS = {
    "mono-08": (0.08, 4, "mono"),
    "mono-14": (0.14, 4, "mono"),
    "mono-22": (0.22, 4, "mono"),
    "rg-14": (0.14, 4, "rg"),
    "oriented-17": (0.17, 4, "oriented"),
    "mono-14-wide": (0.14, 6, "mono"),
}


def guide_from_image(image, size):
    pixels = values(image.convert("L").resize(size, Image.Resampling.LANCZOS))
    pixels = gaussian_filter(pixels, 1.8)
    lo, hi = np.quantile(pixels, [.15, .92])
    return ((pixels - lo) / max(0.05, hi - lo)).clip(0, 1)


def encode(original, guide, level, half_period, style):
    height, width, _ = original.shape
    gate = (1 - original.max(axis=2) * 1.5).clip(0, 1)
    x = (1 - 2 * (np.arange(width) // half_period % 2))[None, :]
    y = (1 - 2 * (np.arange(height) // half_period % 2))[:, None]
    # Light and dark phases have equal area over a complete period.
    if style == "oriented":
        signal = (guide * x + (1 - guide) * y)[..., None]
        underlay = level * (1 + 0.95 * signal)
    else:
        color = np.array([1, -1, 0], dtype=np.float32) if style == "rg" else np.ones(3, dtype=np.float32)
        signal = (guide * x)[..., None] * color
        underlay = level * (1 + 0.95 * signal)
    combined = original + gate[..., None] * underlay
    return Image.fromarray(np.rint(combined.clip(0, 1) * 255).astype(np.uint8))


def measure(image, neutral, original, carrier_level):
    result = {}
    for width in (80, 140, 480):
        candidate = values(thumbnail(image, width))
        without = values(thumbnail(neutral, width))
        benchmark = values(thumbnail(original, width))
        error = np.abs(candidate - benchmark).mean()
        contrast = (candidate - carrier_level).clip(0) / (1 - carrier_level)
        adjusted = np.abs(contrast - benchmark).mean()
        visibility = np.abs(candidate - without).mean()
        result[width] = dict(original_mae=float(error), contrast_adjusted_mae=float(adjusted),
                             motif_minus_neutral_mae=float(visibility))
    return result


def main(reference, motifs, output):
    output.mkdir(parents=True, exist_ok=True)
    original = read(reference)
    rgb = values(original)
    font = ImageFont.truetype("segoeui.ttf", 15)
    metrics = {}
    for path in sorted(motifs.glob("*.png")):
        design = read(path)
        guide = guide_from_image(design, original.size)
        target = output / path.stem
        target.mkdir(exist_ok=True)
        sheet = Image.new("RGB", (220 * len(VARIANTS), 504), "#141417")
        draw = ImageDraw.Draw(sheet)
        results = {}
        for index, (variant, params) in enumerate(VARIANTS.items()):
            image = encode(rgb, guide, *params)
            image.save(target / f"{variant}.png")
            neutral = encode(rgb, np.zeros_like(guide), *params)
            results[variant] = measure(image, neutral, original, params[0])
            x = index * 220
            draw.text((x + 15, 16), variant, font=font, fill="white")
            sheet.paste(thumbnail(image, 80), (x + 70, 48))
            sheet.paste(thumbnail(image, 200), (x + 10, 192))
        sheet.save(target / "compare.png")
        metrics[path.stem] = results
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("motifs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.reference, args.motifs, args.output)
