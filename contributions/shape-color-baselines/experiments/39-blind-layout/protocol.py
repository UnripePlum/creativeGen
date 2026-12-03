"""Build the shared low-resolution signal and procedural layout controls."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "35-controlled-illusion"))
from compare import BANDS, HEIGHT, PITCH, WIDTH, read, values
from palette_projection import PALETTE

ROWS, GAIN = 126, 0.35
CONTROL_SEED = 39


def signal(source, output):
    """Remove sub-lane position information by averaging the generated portrait."""
    output.mkdir(parents=True, exist_ok=True)
    portrait = read(source)
    reduced = portrait.resize((BANDS, ROWS), Image.Resampling.BOX)
    budget = values(reduced) * GAIN
    np.save(output / "budget.npy", budget, allow_pickle=False)
    (output / "signal.json").write_text(json.dumps({
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "input_size": [BANDS, ROWS], "gain": GAIN,
    }, indent=2) + "\n", encoding="utf-8")
    return budget


def expand(budget):
    if budget.shape != (ROWS, BANDS, 3) or not np.isfinite(budget).all():
        raise ValueError("Expected a finite 126-by-12 RGB budget")
    times = np.linspace(0, ROWS - 1, HEIGHT)
    return np.stack([np.interp(times, np.arange(ROWS), budget[:, band, color])
                     for band in range(BANDS) for color in range(3)], axis=1).reshape(HEIGHT, BANDS, 3)


def support(target):
    white = target.min(axis=2, keepdims=True)
    widths = PITCH * np.concatenate((white, target - white), axis=2)
    return widths, PITCH - 2 - widths.sum(axis=2)


def raster(target, free_fraction):
    widths, travel = support(target)
    ends = 1 + (free_fraction * travel)[..., None] + widths.cumsum(axis=2)
    starts = ends - widths
    x = np.arange(PITCH)
    coverage = (np.minimum(x + 1, ends[..., None]) - np.maximum(x, starts[..., None])).clip(0)
    color = np.einsum("hbkx,kc->hbxc", coverage, PALETTE)
    if np.max(np.abs(color.mean(axis=2) - target)) > 1e-6:
        raise AssertionError("The palette layout changed the shared RGB budget")
    return color.reshape(HEIGHT, WIDTH, 3)


def wave(target, seed):
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal((HEIGHT, BANDS))
    long = gaussian_filter1d(samples, 30, axis=0)
    short = gaussian_filter1d(samples, 6, axis=0)
    wobble = 0.72 * long / long.std() + 0.28 * short / short.std()
    return raster(target, 0.50 + 0.18 * np.tanh(wobble))


def save(rgb, path):
    Image.fromarray(np.rint(rgb.clip(0, 1) * 255).astype(np.uint8)).save(path)


def main(source, output):
    budget = signal(source, output)
    target = expand(budget)
    save(raster(target, 0.5), output / "rule-centered.png")
    save(wave(target, CONTROL_SEED), output / "rule-wave.png")
    print(f"Generated the shared {BANDS} x {ROWS} measurement and two exact-budget controls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
