"""Test whether red-free color cues survive encoding into narrow bands."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PALETTE = np.array([[1, 1, 1], [0, 1, 1], [0, 1, 0], [0, 0, 1]])
BANDS = (12, 16, 24)
SUBPIXELS = 40
HEIGHT = 768
GAIN = .76


def encode(artwork, bands, backdrop=None):
    target = np.asarray(artwork.resize((bands, HEIGHT), Image.Resampling.BOX), dtype=float) / 255
    r, g, b = target.transpose(2, 0, 1)
    assert np.all(r <= np.minimum(g, b))
    common = np.minimum(g, b)
    widths = GAIN * np.stack((r, common-r, g-common, b-common), -1)
    offsets = .13 + .10 * np.tanh((g - g.mean(axis=0)) / .26)
    ends = offsets[..., None] + np.cumsum(widths, axis=-1)
    starts = ends - widths
    sample = np.arange(SUBPIXELS)[None, None, None, :] / SUBPIXELS
    coverage = np.maximum(0, np.minimum(sample + 1 / SUBPIXELS, ends[..., None])
                          - np.maximum(sample, starts[..., None]))
    rgb = np.einsum("hbkx,kc->hbxc", coverage * SUBPIXELS, PALETTE)
    assert np.max(np.abs(rgb.mean(axis=2) - GAIN * target)) < 1e-10
    if backdrop is not None:
        empty = 1 - coverage.sum(axis=2) * SUBPIXELS
        rgb += np.maximum(empty, 0)[..., None] * backdrop
    return Image.fromarray(np.rint(rgb.reshape(HEIGHT, bands * SUBPIXELS, 3) * 255).astype("uint8"))


def audit(image):
    r, g, b = np.asarray(image).transpose(2, 0, 1)
    return int(((r > g) | (r > b)).sum())


def compare_single_counts(single, output, font):
    preview = Image.new("RGB", (953, 449), "#171719")
    draw = ImageDraw.Draw(preview)
    views = ((242, 0, 46), (90, 0, 335), (60, 103, 335), (32, 177, 335))
    checks = {}
    for index, bands in enumerate((12, 14, 16)):
        image = encode(single, bands)
        filename = f"tomato-single-{bands}.png"
        image.save(output / filename)
        x = 22 + 314 * index
        draw.text((x, 15), f"{bands} bands", font=font, fill="white")
        checks[bands] = dict(filename=filename, full_size_violations=audit(image), displayed_views={})
        for width, offset, top in views:
            view = image.resize((width, round(width * single.height / single.width)), Image.Resampling.BOX)
            violations = audit(view)
            assert violations == 0
            checks[bands]["displayed_views"][width] = violations
            preview.paste(view, (x + offset, top))
            draw.text((x + offset, top + view.height + 2), f"{width}", font=font, fill="#bbb")
        assert checks[bands]["full_size_violations"] == 0
    preview.save(output / "tomato-single-counts.png")
    return checks


def main(source, output):
    output.mkdir(exist_ok=True, parents=True)
    with Image.open(source) as photo:
        crop = photo.convert("RGB").crop((250, 110, 750, 510))
        single = photo.convert("RGB").crop((415, 192, 658, 430))
    stricter_source_changes = audit(crop)
    pixels = np.array(crop)
    pixels[..., 0] = np.minimum(pixels[..., 0], pixels[..., 1:].min(-1))
    crop = Image.fromarray(pixels)
    assert audit(crop) == 0
    all_art = [("SDXL crop · channel constraint", crop)]
    stats = {}
    for bands in BANDS:
        art = encode(crop, bands)
        view = art.resize((bands, 24), Image.Resampling.BOX)
        assert audit(art) == 0 and audit(view) == 0
        art.save(output / f"tomato-{bands}.png")
        view.save(output / f"tomato-{bands}-view.png")
        stats[bands] = dict(width=art.width, height=art.height, red_channel_violations=audit(art),
                            reduction_violations=audit(view))
        all_art.append((f"{bands} bands", art))
    try:
        font = ImageFont.truetype("segoeui.ttf", 18)
    except OSError:
        font = ImageFont.load_default(size=18)
    sheet = Image.new("RGB", (1140, 390), "#171719")
    draw = ImageDraw.Draw(sheet)
    for i, (label, art) in enumerate(all_art):
        x = 23 + i * 280
        draw.text((x, 13), label, font=font, fill="white")
        for size, y in ((244, 46), (96, 260), (32, 260)):
            # Each plate has the same display aspect as the source crop.
            sheet.paste(art.resize((size, round(.8*size)), Image.Resampling.BOX),
                        (x + (118 if size == 48 else 0), y))
    sheet.save(output / "tomato-comparison.png")
    pixels = np.array(single)
    pixels[..., 0] = np.minimum(pixels[..., 0], pixels[..., 1:].min(-1))
    single = Image.fromarray(pixels)
    variants = [("Original crop", single), ("12 · Black gaps", encode(single, 12)),
                ("12 · Cyan gaps", encode(single, 12, np.array([.012, .34, .36])))]
    preview = Image.new("RGB", (884, 439), "#171719")
    draw = ImageDraw.Draw(preview)
    single_checks = {}
    for index, (label, image) in enumerate(variants):
        x = 24 + 285 * index
        draw.text((x, 14), label, font=font, fill="white")
        draw.text((x, 306), "Display sizes", font=font, fill="white")
        for offset, width, top in ((0, 242, 44), (0, 68, 337), (101, 36, 337), (180, 24, 337)):
            preview.paste(image.resize((width, round(width * .979)), Image.Resampling.BOX), (x + offset, top))
        single_checks[label] = audit(image)
        assert single_checks[label] == 0
    preview.save(output / "single-tomato.png")
    sparse = encode(single, 12)
    tone = single.resize(sparse.size, Image.Resampling.BILINEAR)
    base = Image.fromarray(np.rint(np.asarray(tone, dtype=float) * GAIN).astype("uint8"))
    density = [("Sparse", sparse), ("30% continuous tone", Image.blend(sparse, base, .30)),
               ("55% continuous tone", Image.blend(sparse, base, .55))]
    preview = Image.new("RGB", (884, 429), "#171719")
    draw = ImageDraw.Draw(preview)
    for index, (label, image) in enumerate(density):
        assert audit(image) == 0
        x = 24 + 285 * index
        draw.text((x, 14), label, font=font, fill="white")
        image.save(output / f"tomato-density-{index}.png")
        for offset, width, top in ((0, 242, 44), (0, 92, 315), (122, 58, 315)):
            preview.paste(image.resize((width, round(width * .979)), Image.Resampling.BOX), (x + offset, top))
    preview.save(output / "tomato-density.png")
    single_counts = compare_single_counts(single, output, font)
    verification = dict(source=str(source), stricter_source_changes=stricter_source_changes, cases=stats,
                        single_variants=single_checks, single_counts=single_counts)
    (output / "tomato-verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    main(args.source, args.output)
