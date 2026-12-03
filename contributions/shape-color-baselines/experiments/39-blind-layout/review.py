"""Screen scale-dependent appearance and verify videos decoded from disk."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from protocol import BANDS, EXPERIMENTS, HEIGHT, PALETTE, PITCH, WIDTH, expand, read, values
from compare import CANVAS, FPS, thumbnail

sys.path.insert(0, str(EXPERIMENTS / "36-near-image"))
from view_delivery import color_error, encode_preview

INCLUDE = ("391", "807", "94")
ENCODE_SCALE = 2
INSPECTION_FRAMES = (0, 70, 100, 130, 167, 245, 276, 310, 356)
BACKGROUND = "#171719"


def palette_stats(image):
    rgb = values(thumbnail(image, 480))
    active = rgb.max(axis=2) > 31 / 255
    distances = ((rgb[..., None, :] - PALETTE) ** 2).sum(axis=3)
    matched = active & (distances.min(axis=2) < 0.09)
    labels = distances.argmin(axis=2)
    connected = 0
    for color in range(len(PALETTE)):
        components, _ = ndimage.label(matched & (labels == color))
        long_ids = np.flatnonzero([box is not None and box[0].stop - box[0].start >= 18
                                   for box in ndimage.find_objects(components)]) + 1
        connected += np.bincount(components.ravel())[long_ids].sum()
    return dict(active=float(active.mean()), pure=float(matched.sum() / active.sum()),
                long_component_pixels=float(connected / active.sum()))


def measure(image, budget):
    rgb = values(image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
    rgb_bands = rgb.reshape(HEIGHT, BANDS, PITCH, 3)
    low = np.asarray(Image.fromarray((budget * 255).round().astype(np.uint8)).resize((40, 60), Image.Resampling.BILINEAR))
    reduced = values(thumbnail(image, 40))
    smooth = lambda data: ndimage.uniform_filter(data, size=(5, 5, 1), mode="nearest")
    mass = np.maximum(rgb_bands.max(axis=3) - .14, 0) ** 2
    sums = mass.sum(axis=2)
    centers = (mass * np.arange(PITCH)).sum(axis=2) / np.maximum(sums, 1e-9)
    separation = 4
    reliable = (sums[separation:] > 2) & (sums[:-separation] > 2)
    step = np.abs(centers[separation:] - centers[:-separation])[reliable]
    return dict(budget_mae=float(np.abs(rgb_bands.mean(axis=2) - expand(budget)).mean()),
                broad_mae=float(np.abs(smooth(reduced) - smooth(low.astype(np.float32) / 255)).mean()),
                phase_step_p95=float(np.quantile(step, .95)) if step.size else None,
                **palette_stats(image))


def sources(root, original):
    cases = { "reference-12": original }
    for kind in ("centered", "wave", "fitted", "regularized"):
        candidate = root / "common" / f"rule-{kind}.png"
        if candidate.exists():
            cases[f"rule-{kind}"] = candidate
    for seed in INCLUDE:
        for kind in ("unguided", "guided", "guided-internal-target", "direct", "refined", "ordered"):
            folder = kind if kind in ("direct", "refined", "ordered") else "pilot"
            candidate = root / folder / f"{seed}-{kind}.png"
            if candidate.exists():
                cases[f"{kind}-{seed}"] = candidate
    return cases


def board(root, images, numbers):
    cell_width, cell_height, columns = 298, 548, 4
    board = Image.new("RGB", (columns * cell_width, ((len(images) + columns - 1) // columns) * cell_height), BACKGROUND)
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype("segoeui.ttf", 17)
    for index, (name, im) in enumerate(images.items()):
        x, y = index % columns * cell_width, index // columns * cell_height
        center = x + cell_width // 2
        draw.text((center, y + 19), name, fill="#eeeeee", anchor="mm", font=font)
        board.paste(thumbnail(im, 80), (center - 40, y + 40))
        board.paste(thumbnail(im, 218), (center - 109, y + 170))
        record = numbers[name]
        label = f"{record['broad_mae']:.3f} broad MAE   {record['pure']:.0%} palette"
        draw.text((center, y + 515), label, fill="#eeeeee", anchor="mm", font=font)
    board.save(root / "comparison.png")


def decoded_timeline(movie, target):
    ffprobe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                       "-show_streams", "-of", "json", str(movie)])
    stream = json.loads(ffprobe)["streams"][0]
    if int(stream["nb_frames"]) != 357 or stream["r_frame_rate"] != f"{FPS}/1":
        raise ValueError(f"Unexpected duration or FPS in {movie}")
    filters = "+".join(f"eq(n\\,{n})" for n in INSPECTION_FRAMES)
    w, h = CANVAS
    decoded = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(movie),
        "-vf", f"select={filters},scale={w}:{h}:flags=area",
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ])
    data = np.frombuffer(decoded, dtype=np.uint8).reshape(len(INSPECTION_FRAMES), h, w, 3)
    thumb_w, thumb_h = 320, 256
    sheet = Image.new("RGB", (thumb_w * 3, (thumb_h + 24) * 3), BACKGROUND)
    painter = ImageDraw.Draw(sheet)
    for i, (frame, raster) in enumerate(zip(INSPECTION_FRAMES, data, strict=True)):
        x, y = i % 3 * thumb_w, i // 3 * (thumb_h + 24)
        painter.text((x + 10, y + 3), f"{frame / FPS:.2f}s", fill="#eeeeee")
        im = Image.fromarray(raster)
        sheet.paste(im.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (x, y + 24))
    sheet.save(target / "decoded-timeline.png")
    Image.fromarray(data[0]).save(target / "decoded-opening.png")
    Image.fromarray(data[4]).save(target / "decoded-enlarged.png")
    return dict(frames=int(stream["nb_frames"]), fps=FPS, duration=float(stream["duration"]))


def export(root, name, image):
    output = root / "review" / name
    output.mkdir(parents=True, exist_ok=True)
    thumbnail(image, 80).save(output / "80px.png")
    thumbnail(image, 480).save(output / "480px.png")
    movie = output / "zoom.mp4"
    encode_preview(image, movie, ENCODE_SCALE)
    return dict(**decoded_timeline(movie, output), compression=color_error(image, movie, ENCODE_SCALE))


def trace_board(root):
    ordered = root / "ordered"
    steps = (7, 15, 23, 29, 30)
    conditions = (("391-unguided", "SDXL + LoRA"), ("391-ordered", "SDXL + LoRA with color constraints"))
    captures = [ordered / mode / f"step-{step:02d}.png" for mode, _ in conditions for step in steps]
    captures.extend(ordered / f"{mode}.png" for mode, _ in conditions)
    if not all(path.is_file() for path in captures):
        return
    canvas = Image.new("RGB", (1140, 625), BACKGROUND)
    painter = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("segoeui.ttf", 17)
    for row, (mode, label) in enumerate(conditions):
        y = 310 * row
        painter.text((16, y + 12), label, fill="#eeeeee", font=font)
        paths = [(f"DDIM {step}", ordered / mode / f"step-{step:02d}.png") for step in steps]
        paths.append(("Final decode", ordered / f"{mode}.png"))
        for column, (caption, file) in enumerate(paths):
            x = 190 * column
            painter.text((x + 16, y + 42), caption, fill="#eeeeee", font=font)
            image = read(file)
            canvas.paste(thumbnail(image, 152), (x + 16, y + 73))
    canvas.save(root / "denoising.png")


def main(root, original, video_names):
    images = {name: read(path) for name, path in sources(root, original).items()}
    target = np.load(root / "common" / "budget.npy", allow_pickle=False)
    numbers = {name: measure(image, target) for name, image in images.items()}
    board(root, images, numbers)
    trace_board(root)
    metrics = root / "metrics.json"
    metrics.write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    for name, row in numbers.items():
        print(name, {key: round(value, 4) if value is not None else None for key, value in row.items()}, flush=True)
    if video_names:
        metadata = root / "videos.json"
        video = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
        video.update((name, export(root, name, images[name])) for name in video_names)
        metadata.write_text(json.dumps(video, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("--videos", nargs="+")
    args = parser.parse_args()
    main(args.root, args.original, args.videos)
