"""Test local color grouping while preserving the source's horizontal color totals."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


BANDS = 12
levels = np.arange(256) / 255
LINEAR = np.where(levels <= .04045, levels / 12.92, ((levels + .055) / 1.055) ** 2.4)


def controls(source):
    height, width, _ = source.shape
    bands = source.reshape(height, BANDS, width // BANDS, 3)
    mixed = bands.copy()
    shuffled = bands.copy()
    rng = np.random.default_rng(391)
    lit = bands.max(axis=-1) > 31
    for row, band in np.argwhere(lit.sum(axis=-1) > 1):
        positions = np.flatnonzero(lit[row, band])
        colors = bands[row, band, positions]
        target = LINEAR[colors].mean(axis=0)
        high = np.searchsorted(LINEAR, target).clip(1, 255)
        low = high - 1
        fraction = (target - LINEAR[low]) / (LINEAR[high] - LINEAR[low])
        take_high = np.rint(len(positions) * fraction).astype(int)
        mixed[row, band, positions] = low
        for channel, pixel_count in enumerate(take_high):
            mixed[row, band, positions[:pixel_count], channel] = high[channel]
        shuffled[row, band, positions] = colors[rng.permutation(len(positions))]

    assert np.array_equal(bands.sum(axis=2), shuffled.sum(axis=2))
    mean_error = np.abs(LINEAR[bands].mean(axis=2) - LINEAR[mixed].mean(axis=2))
    assert mean_error.max() < 0.0001
    return mixed.reshape(source.shape), shuffled.reshape(source.shape), mean_error.max().item()


def main(source, output):
    output.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        original = np.asarray(im.convert("RGB"))
    mixed, shuffled, error = controls(original)
    sheet = Image.new("RGB", (925, 550), "#16171a")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("malgun.ttf", 18)
    cases = (("원색 띠가 이어짐", None, original), ("같은 빛을 띠 안에서 섞음", "mixed", mixed),
             ("원색은 유지 · 위치를 섞음", "shuffled", shuffled))
    for col, (label, name, rgb) in enumerate(cases):
        x = 13 + 304 * col
        image = Image.fromarray(rgb)
        if name:
            image.save(output / f"control-{name}.png")
        draw.text((x, 12), label, font=font, fill="white")
        sheet.paste(image.resize((80, 120), Image.Resampling.LANCZOS), (x + 92, 43))
        sheet.paste(image.resize((240, 360), Image.Resampling.LANCZOS), (x, 177))
    sheet.save(output / "grouping-control.png")
    settings = dict(bands=BANDS, shuffled_same_pixel_multiset=True, mixed_max_linear_mean_error=error)
    (output / "grouping-control.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
