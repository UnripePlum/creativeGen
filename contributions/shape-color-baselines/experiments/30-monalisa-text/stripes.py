"""Encode the two generated portraits as variable-width RGB stripes."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


COUNTS = (7, 10, 13, 16, 19, 21)
WIDTH = 960
THUMB_WIDTH = 72
CHANNEL_WIDTH = 0.087 / 60
PALETTE = np.array([[255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.float32)


def encode(photo: Image.Image, count: int) -> Image.Image:
    height = round(photo.height * WIDTH / photo.width)
    band_width = round(WIDTH / count)
    samples = np.asarray(photo.resize((count, height), Image.Resampling.BOX), dtype=np.float32)

    channel_widths = samples * (band_width * CHANNEL_WIDTH)
    white_width = channel_widths.min(axis=2, keepdims=True)
    widths = np.concatenate((white_width, channel_widths - white_width), axis=2)
    ends = np.cumsum(widths, axis=2)[..., None]
    starts = ends - widths[..., None]
    columns = np.arange(band_width, dtype=np.float32)[None, None, None, :]
    coverage = np.maximum(0, np.minimum(columns + 1, ends) - np.maximum(columns, starts))
    bands = np.rint(np.einsum("hbwx,wc->hbxc", coverage, PALETTE)).astype(np.uint8)

    recovered = bands.sum(axis=2) / (255 * band_width * CHANNEL_WIDTH)
    if np.count_nonzero(bands.max(axis=(0, 2, 3))) != count or np.abs(recovered - samples).mean() >= 0.1:
        raise ValueError(f"Stripe encoding did not preserve the {count} sampled columns")

    image = Image.fromarray(bands.reshape(height, band_width * count, 3))
    return image.resize((WIDTH, height), Image.Resampling.LANCZOS)


def main(run: Path) -> None:
    refinement = run / "refine"
    crops = json.loads((refinement / "crop.json").read_text(encoding="utf-8"))
    output = run / "stripes"
    output.mkdir(parents=True, exist_ok=True)

    for seed, crop in zip((94, 391), crops, strict=True):
        with Image.open(refinement / crop["source"]) as source:
            photo = source.convert("RGB").crop(tuple(crop["box_xyxy"]))
        for count in COUNTS:
            image = encode(photo, count)
            stem = f"{seed}-{count:02d}"
            image.save(output / f"{stem}.png")
            thumbnail_size = (THUMB_WIDTH, round(image.height * THUMB_WIDTH / image.width))
            image.resize(thumbnail_size, Image.Resampling.LANCZOS).save(output / f"{stem}-small.png")

    shutil.copyfile(Path(__file__).with_name("stripes.html"), output / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
