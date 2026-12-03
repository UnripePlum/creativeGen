"""Test several ways of putting a generated motif into sparse RGB signal geometry."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "35-controlled-illusion"))
from compare import read, thumbnail, values
from trace_waveform import HEIGHT, LUMA, PALETTE, STEPS, WIDTH, render, sample

BANDS, PITCH, GAIN = 12, WIDTH // 12, 0.35
PIXEL_X = np.arange(PITCH, dtype=np.float32)[None, None, None, :]
MODES = ("shift", "split", "prism", "weave")


def layout(source):
    final = read(source / "step-400-391.png")
    traces = [read(source / f"step-400-391-step-{tick:02d}.png") for tick in STEPS]
    samples = sample(final, BANDS)
    early, middle, late = [sample(trace, BANDS) for trace in traces]
    drift = (0.62 * (middle - early) + 0.25 * (late - middle) + 0.13 * (samples - late)) @ LUMA
    x = PITCH * (0.17 + 0.12 * np.tanh(drift / 0.18))
    white = samples.min(axis=2, keepdims=True)
    widths = PITCH * GAIN * np.concatenate((white, samples - white), axis=2)
    separation = PITCH * (0.007 + 0.010 * np.tanh(np.abs(middle - early) / 0.18))
    gaps = np.concatenate((np.zeros_like(white), separation), axis=2)
    ends = x[..., None] + (widths + gaps).cumsum(axis=2)
    starts = ends - widths
    original, _ = render(final, traces, count=BANDS, gain=GAIN)
    return starts, ends, widths, gaps, samples * GAIN, original


def motif_signal(image):
    thin = image.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    bright = gaussian_filter(values(thin), sigma=(4.0, 5.0))
    stripe_cells = bright.reshape(HEIGHT, BANDS, PITCH)
    return ((np.quantile(stripe_cells, 0.79, axis=2) - 0.13) / 0.47).clip(0, 1)


def raster(starts, ends):
    coverage = np.maximum(0, np.minimum(PIXEL_X + 1, ends[..., None]) -
                          np.maximum(PIXEL_X, starts[..., None]))
    return np.einsum("hbkx,kc->hbxc", coverage, PALETTE)


def luma_centers(starts, ends, widths):
    weight = widths * (PALETTE @ LUMA)
    return ((starts + ends) * 0.5 * weight).sum(axis=2) / weight.sum(axis=2).clip(1e-6)


def transform(layout_data, signal, amount, mode):
    starts, ends, widths, gaps, budget, _ = layout_data
    left = starts[..., :1]
    right = ends[..., -1:]
    signal = signal[..., None].astype(np.float64)
    max_right = PITCH - 1 - right
    if mode == "shift":
        shift = (amount * signal).clip(0, max_right)
        packed = raster(starts + shift, ends + shift)
    elif mode in ("split", "weave"):
        # Two half-width copies. The separation is centered on the original footprint.
        span = right - left
        first = 0.5 * (starts - left) + left
        a = np.minimum(amount * signal, np.minimum(left - 1, max_right).clip(0))
        second = first + span * 0.5
        if mode == "weave":
            # Switch the order across both copies while keeping the pigment quantity.
            reversed_first = left + span * 0.5 - (0.5 * (ends - left))
            blend = signal
            # Blend between two separate valid layouts to avoid overlapping pigments.
            regular = raster(0.5 * (starts - left) + left - a, 0.5 * (ends - left) + left - a)
            regular += raster(0.5 * (starts - left) + left + span * 0.5 + a,
                              0.5 * (ends - left) + left + span * 0.5 + a)
            reversed_mix = raster(reversed_first - a, reversed_first + widths * 0.5 - a)
            reversed_mix += raster(reversed_first + span * 0.5 + a,
                                   reversed_first + span * 0.5 + widths * 0.5 + a)
            packed = regular * (1 - blend[..., None]) + reversed_mix * blend[..., None]
        else:
            packed = raster(first - a, first + widths * 0.5 - a)
            packed += raster(second + a, second + widths * 0.5 + a)
        original = raster(starts, ends)
        packed = (1 - signal[..., None]) * original + signal[..., None] * packed
    elif mode == "prism":
        # Reallocate white energy to equal amounts of monochrome R, G, and B.
        excess = widths[..., :1] * signal * amount
        remaining = np.concatenate((widths[..., :1] - excess, widths[..., 1:] + excess), axis=2)
        high = (remaining + gaps).cumsum(axis=2)
        low = high - remaining
        midpoint = luma_centers(starts, ends, widths)
        relative_center = luma_centers(low, high, remaining)
        begin = (midpoint - relative_center)[..., None].clip(1, PITCH - 1 - high[..., -1:])
        packed = raster(low + begin, high + begin)
    else:
        raise ValueError(mode)
    if packed.max() > 1 + 1e-8:
        raise ValueError(f"{mode} overflowed color gamut: {packed.max()}")
    if np.abs(packed.mean(axis=2) - budget).max() > 1e-8:
        raise ValueError(f"{mode} changed the row-strip RGB integral")
    return Image.fromarray(np.rint(packed.reshape(HEIGHT, WIDTH, 3).clip(0, 1) * 255).astype(np.uint8))


def main(source, images, output):
    output.mkdir(parents=True, exist_ok=True)
    data = layout(source)
    original = data[-1]
    reference = values(thumbnail(original, 80))
    blurred = values(thumbnail(original, 80).filter(ImageFilter.GaussianBlur(2)))
    records = {}
    for filename in sorted(images.glob("*.png")):
        design = read(filename)
        signal = motif_signal(design)
        sheet = Image.new("RGB", (250 * (len(MODES) + 1), 560), "#111215")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.truetype("segoeui.ttf", 15)
        draw.text((20, 25), filename.stem, font=font, fill="white")
        sheet.paste(thumbnail(design, 214), (18, 190))
        outputs = output / filename.stem
        outputs.mkdir(exist_ok=True)
        records[filename.stem] = {}
        for index, (mode, amount) in enumerate(zip(MODES, (25, 20, 0.85, 20)), start=1):
            art = transform(data, signal, amount, mode)
            art.save(outputs / f"{mode}.png")
            small = thumbnail(art, 80)
            x = index * 250
            draw.text((x + 22, 25), mode, font=font, fill="white")
            sheet.paste(small, (x + 85, 49))
            sheet.paste(thumbnail(art, 214), (x + 18, 190))
            records[filename.stem][mode] = dict(amount=amount,
                                               small_mae=float(np.abs(values(small) - reference).mean()),
                                               blur_mae=float(np.abs(values(small.filter(ImageFilter.GaussianBlur(2))) - blurred).mean()))
        sheet.save(outputs / "compare.png")
        print(filename.stem, records[filename.stem], flush=True)
    (output / "metrics.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("motifs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.motifs, args.output)
