"""Review matched completions and make a presentation cut from verified PNGs."""

import argparse
from itertools import chain
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "32-monalisa-zoom"))
from make_demo import CANVAS, FPS, frame

FAR, NEAR = 60, 480
OPENING, ZOOM, HOLD, PAIRED = 54, 96, 58, 150
W, H = CANVAS
INK, MUTED, BACKGROUND = "#f0f0f3", "#b1b4bb", "#111215"


def read(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def resize(image, size):
    return image.resize(size, Image.Resampling.LANCZOS)


def cases(root):
    folders = {391: root / "balanced", 807: root / "balanced-check"}
    metadata = {seed: json.loads((folder / "settings.json").read_text(encoding="utf-8"))
                for seed, folder in folders.items()}
    inputs = {width: read(folders[391] / f"pixels-{width}.png") for width in (FAR, NEAR)}
    completed = {}
    baselines = {}
    for width, patch in inputs.items():
        for seed, folder in folders.items():
            name = f"{seed}-{width}-exposure"
            entry = metadata[seed]["results"][name]
            output = read(folder / f"{name}.png")
            completed[seed, width] = output
            # Give the rule the same measured display exposure as the model.
            enlarged = np.asarray(patch, dtype=np.float32) / entry["final_gain"]
            corrected = Image.fromarray(np.rint(enlarged.clip(0, 255)).astype(np.uint8))
            baselines[seed, width] = corrected.resize(output.size, Image.Resampling.BICUBIC)
    return inputs, baselines, completed


def compare(root, inputs, baselines, completed):
    size = (228, 342)
    canvas = Image.new("RGB", (1000, 802), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    header = ImageFont.truetype("segoeuib.ttf", 18)
    small = ImageFont.truetype("segoeui.ttf", 16)
    for index, name in enumerate(("Actual observation", "Bicubic · same exposure", "SDXL · seed 391", "SDXL · seed 807")):
        draw.text((16 + 246 * index, 10), name, font=header, fill=INK)
    for row, width in enumerate((FAR, NEAR)):
        top = 34 + 382 * row
        patch = inputs[width]
        labels = (f"{width}px view · {patch.width} × {patch.height} samples",
                  f"Resize from {patch.width} × {patch.height}", f"{width}px view", f"{width}px view")
        images = (patch.resize(size, Image.Resampling.NEAREST), resize(baselines[391, width], size),
                  resize(completed[391, width], size), resize(completed[807, width], size))
        for column, (name, picture) in enumerate(zip(labels, images, strict=True)):
            x = 16 + 246 * column
            draw.text((x, top), name, font=small, fill=MUTED)
            canvas.paste(picture, (x, top + 24))
    canvas.save(root / "comparison.png")


def pair_card(completed, seed):
    canvas = Image.new("RGB", CANVAS, BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype("segoeuib.ttf", 27)
    small = ImageFont.truetype("segoeui.ttf", 17)
    draw.text((W // 2, 24), "SDXL completions from two viewing sizes", font=title, fill=INK, anchor="mt")
    for width, center, label in ((FAR, 276, "Small view"), (NEAR, 684, "Large view")):
        draw.text((center, 73), f"{label} · {width}px", font=small, fill=MUTED, anchor="mt")
        image = resize(completed[seed, width], (360, 540))
        canvas.paste(image, (center - 180, 105))
    draw.text((W // 2, 694), f"Same 12 stripes and same seed ({seed}) · Empty text prompt",
              fill=MUTED, font=small, anchor="mm")
    return canvas


def encode(movie, artwork, card):
    video_width, video_height = W * 2, H * 2
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{video_width}x{video_height}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(movie)]
    def pixels(image):
        return image.resize((video_width, video_height), Image.Resampling.NEAREST).tobytes()

    with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
        zoom = ((frame(artwork, round(FAR * (NEAR / FAR) ** (index / (ZOOM - 1)))), 1)
                for index in range(ZOOM))
        beats = chain(((frame(artwork, FAR), OPENING),), zoom, ((frame(artwork, NEAR), HOLD), (card, PAIRED)))
        for image, count in beats:
            rgb = pixels(image)
            for _ in range(count):
                ffmpeg.stdin.write(rgb)
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("Failed to encode the viewing-size demo")


def verify(movie, artwork, card):
    payload = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-select_streams", "v:0",
                                       "-of", "json", str(movie)])
    stream = json.loads(payload)["streams"][0]
    n = OPENING + ZOOM + HOLD + PAIRED
    if int(stream["nb_frames"]) != n or stream["r_frame_rate"] != f"{FPS}/1":
        raise ValueError("Unexpected frame count or rate")
    indices = (0, OPENING + ZOOM // 2, OPENING + ZOOM + 6, OPENING + ZOOM + HOLD, n - 1)
    pattern = "+".join(f"eq(n\\,{index})" for index in indices)
    samples = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(movie), "-vf", f"select={pattern}",
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ])
    frames = np.frombuffer(samples, np.uint8).reshape(len(indices), H * 2, W * 2, 3)
    images = [Image.fromarray(frame).resize((W, H), Image.Resampling.BOX) for frame in frames]
    references = frame(artwork, FAR), frame(artwork, NEAR), card
    errors = {}
    for label, sample, source in zip(("small", "large", "pair"), (0, 2, 3), references, strict=True):
        gap = np.abs(np.asarray(images[sample], dtype=np.float32) - np.asarray(source)).mean()
        if gap > 2:
            raise ValueError(f"Wrong or visibly inaccurate {label} frame in {movie}")
        errors[label] = float(gap)
    sheet = Image.new("RGB", (960, 768), BACKGROUND)
    for i in range(4):
        tile = resize(images[i], (480, 384))
        sheet.paste(tile, ((i % 2) * 480, (i // 2) * 384))
    sheet.save(movie.with_name("decoded-frames.png"))
    return dict(frames=n, duration=float(stream["duration"]), resolution=[stream["width"], stream["height"]],
                fps=FPS, frame_indices=indices, rgb_mae_255=errors)


def main(root, source, seed):
    inputs, baselines, completed = cases(root)
    compare(root, inputs, baselines, completed)
    artwork = read(source)
    card = pair_card(completed, seed)
    card.save(root / "pair-card.png")
    movie = root / "viewing-size-demo.mp4"
    encode(movie, artwork, card)
    metrics = verify(movie, artwork, card)
    (root / "delivery.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--seed", type=int, choices=(391, 807), default=391)
    args = parser.parse_args()
    main(args.root, args.source, args.seed)
