"""Compare color context around exactly matched neutral waveform pixels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt


LUMA = np.array([.2126, .7152, .0722])
PALETTE = np.array([[.96, .025, .030], [.006, .61, .66]])
KINDS = ("edge", "band", "wide", "balanced")


def linear(rgb):
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def code(rgb):
    rgb = rgb.clip(0, 1)
    srgb = np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)
    return np.rint(srgb * 255).astype("uint8")


def sample(source, kind):
    rgb = linear(source / 255.0)
    y = rgb @ LUMA
    stroke = source.max(-1) >= 36
    gap = distance_transform_edt(~stroke)
    neutral = .024 + .68 * y
    if kind == "edge":
        background = .016 + .095 * np.exp(-gap / 11)
        phase = np.ones_like(y)
    elif kind == "band":
        phase = np.cos(gap * np.pi / 11)
        background = .025 + .10 * np.exp(-gap / 27) * (.64 + .36 * phase**2)
    elif kind == "wide":
        phase = np.ones_like(y)
        row = np.linspace(0, np.pi, len(y))[:, None]
        background = .022 + .039 * np.sin(row) + .075 * np.exp(-gap / 29)
    else:
        # Swap equal areas of two colors within each row of each waveform band.
        # The mean RGB in every such band is invariant under the swap.
        bands = 12
        h, w = y.shape
        assert w % bands == 0
        gap_cells = gap.reshape(h, bands, -1)
        order = np.argsort(gap_cells, axis=-1, kind="stable")
        rank = np.argsort(order, axis=-1, kind="stable")
        active = (gap_cells > 0).sum(-1, keepdims=True)
        after_line = rank - (gap_cells.shape[-1] - active)
        phase = np.where(after_line < active // 2, 1, -1).reshape(y.shape)
        odd_spare = (after_line == active - 1) & (active % 2 == 1)
        background = np.full_like(y, .047)
    y = np.where(stroke, neutral, background)
    paired = []
    inks = linear(PALETTE)
    inks /= (inks @ LUMA)[:, None]
    for idx in range(2):
        # Both palettes have unit luminance before tint strength is applied.
        selector = ((phase < 0).astype("int") + idx) % 2
        tint = 1 + .93 * (inks[selector] - 1)
        if kind == "balanced":
            tint[odd_spare.reshape(y.shape)] = 1
        rgb = np.where(stroke[..., None], y[..., None], y[..., None] * tint)
        paired.append(code(rgb))
    plain = code(np.repeat(y[..., None], 3, -1))
    assert np.array_equal(paired[0][stroke], paired[1][stroke])
    if kind == "balanced":
        totals = [pixels.reshape(h, bands, -1, 3).sum(2) for pixels in paired]
        assert np.array_equal(*totals)
    error = np.abs(linear(paired[0] / 255.0) @ LUMA - linear(paired[1] / 255.0) @ LUMA)
    assert error.max() < .006
    return paired, plain, stroke, float(error.max())


def board(output, images):
    try:
        font = ImageFont.truetype("segoeui.ttf", 19)
    except OSError:
        font = ImageFont.load_default(size=19)
    width = 308
    height = round(width * images[0].height / images[0].width)
    page = Image.new("RGB", (3 * width + 88, height + 213), "#171719")
    caption = ImageDraw.Draw(page)
    for idx, (scene, label) in enumerate(zip(images, ("A", "B", "Neutral surround"))):
        x = 24 + idx * (width + 20)
        caption.text((x, 13), label, font=font, fill="white")
        page.paste(scene.resize((width, height), Image.Resampling.LANCZOS), (x, 47))
        for offset, small_width in enumerate((55, 92)):
            size = (small_width, round(small_width * scene.height / scene.width))
            page.paste(scene.resize(size, Image.Resampling.LANCZOS),
                       (x + offset * 96, height + 65))
    page.save(output)


def main(source, output):
    output.mkdir(exist_ok=True, parents=True)
    with Image.open(source) as original:
        source_rgb = np.array(original.convert("RGB"))
    details = {}
    for kind in KINDS:
        paired, plain, stroke, error = sample(source_rgb, kind)
        images = [Image.fromarray(item) for item in (*paired, plain)]
        for stem, item in zip(("A", "B", "gray"), images):
            item.save(output / f"{kind}-{stem}.png")
        board(output / f"{kind}-comparison.png", images)
        details[kind] = dict(same_neutral_pixels=int(stroke.sum()), peak_linear_luma_error=error,
                             neutral_pixel_rgb_sha256=hashlib.sha256(paired[0][stroke].tobytes()).hexdigest(),
                             row_band_rgb_totals_equal=kind == "balanced")
    Image.fromarray(stroke).save(output / "neutral-mask.png")
    (output / "verification.json").write_text(json.dumps(
        dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), results=details),
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
