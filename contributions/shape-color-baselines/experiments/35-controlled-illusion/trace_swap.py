"""Hold the final portrait fixed and render three actual SDXL denoising paths."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from compare import EXPERIMENTS, FPS, export_video, frame, read, thumbnail, values

sys.path.insert(0, str(EXPERIMENTS / "32-monalisa-zoom"))
from trace_waveform import STEPS, render


def join_at_maximum_zoom(output, first_seed, second_seed):
    hold_start = 45 + round(3.2 * FPS)
    hold_end = hold_start + 75
    cut = (
        f"[0:v]trim=end_frame={hold_end},setpts=PTS-STARTPTS[first];"
        f"[1:v]trim=start_frame={hold_start},setpts=PTS-STARTPTS[second];"
        "[first][second]concat=n=2:v=1:a=0"
    )
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(output / str(first_seed) / "zoom.mp4"), "-i", str(output / str(second_seed) / "zoom.mp4"),
        "-filter_complex", cut, "-c:v", "libx264", "-crf", "16", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / "trace-switch.mp4"),
    ], check=True)


def main(reference, extra_tracks, output):
    output.mkdir(parents=True, exist_ok=True)
    final = read(reference / "step-400-391.png")
    variants = {}
    records = {}
    for seed, folder in ((391, reference), (94, extra_tracks), (392, extra_tracks)):
        traces = [read(folder / f"step-400-{seed}-step-{step:02d}.png") for step in STEPS]
        art, measurements = render(final, traces, count=12, gain=0.35)
        variants[seed] = art
        records[seed] = measurements

    original = variants[391]
    row_reference = values(original).reshape(1440, 12, 80, 3).mean(axis=2)
    original_small = thumbnail(original, 80)
    original_blurred = values(original_small.filter(ImageFilter.GaussianBlur(2)))
    original_large = values(thumbnail(original, 480))
    sheet = Image.new("RGB", (1020, 652), "#111215")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("segoeui.ttf", 18)
    for position, (seed, art) in enumerate(variants.items()):
        folder = output / str(seed)
        folder.mkdir(exist_ok=True)
        art.save(folder / "artwork.png")
        frame(art, 80).save(folder / "small.png")
        small = thumbnail(art, 80)
        row_means = values(art).reshape(1440, 12, 80, 3).mean(axis=2)
        error = np.abs(row_means - row_reference).max()
        if error > 0.001:
            raise RuntimeError(f"Changing trace {seed} changed the row color budget by {error}")
        records[seed].update(
            row_rgb_max_delta=float(error),
            small_mae=float(np.abs(values(small) - values(original_small)).mean()),
            blurred_small_mae=float(np.abs(values(small.filter(ImageFilter.GaussianBlur(2))) - original_blurred).mean()),
            large_mae=float(np.abs(values(thumbnail(art, 480)) - original_large).mean()),
        )
        center = position * 340 + 170
        draw.text((center, 24), f"SDXL path {seed}", anchor="mm", font=font, fill="#eeeeee")
        sheet.paste(small, (center - 40, 46))
        sheet.paste(thumbnail(art, 300), (center - 150, 188))
    sheet.save(output / "comparison.png")

    for seed, art in variants.items():
        folder = output / str(seed)
        export_video(art, folder / "zoom.mp4").save(folder / "large.png")
    join_at_maximum_zoom(output, first_seed=391, second_seed=94)
    document = dict(portrait_seed=391, seeds=list(variants), steps=list(STEPS), bands=12, gain=0.35, results=records)
    (output / "metrics.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("extra_tracks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.reference, args.extra_tracks, args.output)
