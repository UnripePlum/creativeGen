"""Compare model and deterministic placements under the same 12-band color budget."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "34-palette"))
sys.path.insert(0, str(EXPERIMENTS / "32-monalisa-zoom"))
from palette_projection import PALETTE, project
from make_demo import CANVAS, FPS, frame, write_video

HEIGHT, WIDTH, BANDS = 1008, 672, 12
PITCH = WIDTH // BANDS
SCALES = (60, 80, 100, 140)


def read(path):
    with Image.open(path) as source:
        return source.convert("RGB")


def values(image):
    return np.asarray(image, dtype=np.float32) / 255


def thumbnail(image, width):
    return image.resize((width, round(width * 1.5)), Image.Resampling.LANCZOS)


def row_budget(reference):
    """Match adaptive average pooling of the reference used in the denoiser."""
    rgb = values(reference)
    height, width = rgb.shape[:2]
    if width % BANDS:
        raise ValueError("Reference width must be divisible by 12")
    rows = rgb.reshape(height, BANDS, width // BANDS, 3).mean(axis=2)
    edges = np.arange(HEIGHT + 1) * height / HEIGHT
    return np.stack([rows[int(lo):int(np.ceil(hi))].mean(axis=0) for lo, hi in zip(edges, edges[1:])])


def centered_basis():
    columns = np.arange(PITCH, dtype=np.float32)
    signal = np.exp(-0.5 * ((columns - (PITCH - 1) / 2) / 8) ** 2)
    return np.broadcast_to(np.tile(signal, BANDS)[None, :, None], (HEIGHT, WIDTH, 3))


def palette_raster(basis, budget):
    image = Image.fromarray(np.rint(project(basis, budget) * 255).astype(np.uint8))
    error = np.abs(values(image).reshape(HEIGHT, BANDS, PITCH, 3).mean(axis=2) - budget).max()
    if error > 0.001:
        raise ValueError(f"Palette raster exceeded its RGB budget tolerance: {error}")
    return image


def measure(image, reference, budget):
    rgb = values(image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
    active = rgb.max(axis=2) > 31 / 255
    d2 = (rgb[active, None, :] - PALETTE[None]) ** 2
    primary = (d2.sum(axis=-1).min(axis=1) < 0.09).mean()
    row_error = np.abs(rgb.reshape(HEIGHT, BANDS, PITCH, 3).mean(axis=2) - budget).mean()
    pixel_error = {
        width: float(np.abs(values(thumbnail(image, width)) - values(thumbnail(reference, width))).mean())
        for width in SCALES
    }
    low_pass = lambda im: values(thumbnail(im, 80).filter(ImageFilter.GaussianBlur(2)))
    blur_error = np.abs(low_pass(image) - low_pass(reference)).mean()
    return dict(rgb_mae_by_width=pixel_error, blurred_80_rgb_mae=float(blur_error),
                row_budget_mae=float(row_error), active_fraction=float(active.mean()),
                primary_fraction_among_active=float(primary))


def export_video(image, path):
    zoom_frames = round(3.2 * FPS)
    total = 45 + zoom_frames + 75 + zoom_frames + 45
    write_video(image, path, thumbnail_width=80, zoom_frames=zoom_frames)
    sample = (0, 45 + zoom_frames // 2, total // 2, total - 1)
    select = "+".join(f"eq(n\\,{index})" for index in sample)
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select={select}",
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    size = CANVAS[0] * CANVAS[1] * 3
    frames = [raw[i:i + size] for i in range(0, len(raw), size)]
    if len(raw) != 4 * size or frames[0] != frames[-1] or len(set(frames)) != 3:
        raise RuntimeError(f"Unexpected zoom frames in {path}")
    return Image.frombytes("RGB", CANVAS, frames[2])


def compare(reference_path, controls, output):
    reference = read(reference_path)
    budget = row_budget(reference)
    reference_basis = values(reference.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR))
    guided = read(controls / "connected.png")
    cases = {
        "original": ("Original thick 12", reference),
        "rule-centered": ("Centered rule", palette_raster(centered_basis(), budget)),
        "rule-matched": ("Rule with reference placement", palette_raster(reference_basis, budget)),
        "sdxl-unguided": ("SDXL without palette guidance", read(controls / "control.png")),
        "sdxl-guided": ("SDXL with palette guidance", guided),
        "sdxl-placement": ("Rule with SDXL placement", palette_raster(values(guided), budget)),
    }
    output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("segoeui.ttf", 16)
    sheet = Image.new("RGB", (len(cases) * 245, 499), "#111215")
    draw = ImageDraw.Draw(sheet)
    metrics = {}
    for index, (name, (label, image)) in enumerate(cases.items()):
        folder = output / name
        folder.mkdir(exist_ok=True)
        image.save(folder / "artwork.png")
        frame(image, 80).save(folder / "small.png")
        if name in ("rule-matched", "sdxl-guided", "sdxl-placement"):
            exact_frame = export_video(image, folder / "zoom.mp4")
            exact_frame.save(folder / "large.png")
        else:
            frame(image, 480).save(folder / "large.png")
        metrics[name] = measure(image, reference, budget)
        center = 245 * index + 122
        draw.text((center, 24), label, anchor="mm", font=font, fill="#eeeeee")
        sheet.paste(thumbnail(image, 80), (center - 40, 46))
        sheet.paste(thumbnail(image, 204), (center - 102, 181))
    sheet.save(output / "comparison.png")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for name, result in metrics.items():
        print(name, f"80px error={result['rgb_mae_by_width'][80]:.4f}",
              f"blurred error={result['blurred_80_rgb_mae']:.4f}",
              f"budget error={result['row_budget_mae']:.4f}",
              f"palette={result['primary_fraction_among_active']:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("sdxl", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.sdxl, args.output)
