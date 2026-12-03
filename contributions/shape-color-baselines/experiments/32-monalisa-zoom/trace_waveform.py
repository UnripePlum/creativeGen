"""Plot final RGB amplitudes and denoising drift in the same sparse image."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


COUNTS = (10, 13, 16, 19)
STEPS = (8, 15, 22)
WIDTH, HEIGHT = 960, 1440
GAIN = 0.31
LUMA = np.array([0.2126, 0.7152, 0.0722])
PALETTE = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])


def sample(image, count):
    return np.asarray(image.resize((count, HEIGHT), Image.Resampling.BOX), dtype=np.float64) / 255


def render(final, trace, count, gain=GAIN):
    samples = sample(final, count)
    early, middle, late = (sample(image, count) for image in trace)
    drift = (0.62 * (middle - early) + 0.25 * (late - middle) + 0.13 * (samples - late)) @ LUMA
    anchor_x = 0.17 + 0.12 * np.tanh(drift / 0.18)
    white = samples.min(axis=2, keepdims=True)
    widths = gain * np.concatenate((white, samples - white), axis=2)
    separation = 0.007 + 0.010 * np.tanh(np.abs(middle - early) / 0.18)
    gaps = np.concatenate((np.zeros_like(white), separation), axis=2)
    ends = anchor_x[..., None] + np.cumsum(widths + gaps, axis=2)
    starts = ends - widths
    assert ends.max() < 1

    band_width = round(WIDTH / count)
    x = (np.arange(band_width) / band_width)[None, None, None, :]
    coverage = np.maximum(0, np.minimum(x + 1 / band_width, ends[..., None]) - np.maximum(x, starts[..., None]))
    rgb = np.einsum("hbwx,wc->hbxc", coverage * band_width, PALETTE)
    assert np.max(np.abs(rgb.mean(axis=2) - samples * gain)) < 1e-10
    pixels = np.rint(rgb.reshape(HEIGHT, band_width * count, 3) * 255).astype(np.uint8)
    image = Image.fromarray(pixels).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    lit = (np.asarray(image).max(axis=2) > 31).mean()
    return image, {"signal_fraction": float(lit), "column_rms_motion": float((anchor_x - 0.17).std())}


def main(directory, prefix, counts, gain, output):
    output.mkdir(parents=True, exist_ok=True)
    final = Image.open(directory / f"{prefix}.png").convert("RGB")
    trace = [Image.open(directory / f"{prefix}-step-{step:02d}.png").convert("RGB") for step in STEPS]
    records = []
    for count in counts:
        image, measurements = render(final, trace, count, gain)
        image.save(output / f"signal-{count}.png")
        records.append(dict(count=count, **measurements))
        print(count, measurements, flush=True)
    (output / "waveform-settings.json").write_text(
        json.dumps(dict(source=prefix, denoising_steps=STEPS, gain=gain, variants=records), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefix", default="step-400-391")
    parser.add_argument("--counts", nargs="+", type=int, default=COUNTS)
    parser.add_argument("--gain", type=float, default=GAIN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.gain < 1:
        parser.error("--gain must be between 0 and 1")
    main(args.directory, args.prefix, args.counts, args.gain, args.output or args.directory)
