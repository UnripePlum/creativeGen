"""Calibrate the two light fields of a generated still life and sweep the common target color."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt


SOURCE = 680
CENTERS = ((283, 343), (844, 364))
CORE_RADIUS = 146
OUTLINES = (
    ((276, 105), (324, 108), (371, 122), (414, 145), (450, 176), (479, 215),
     (500, 262), (513, 316), (516, 363), (503, 414), (479, 465), (441, 516),
     (391, 553), (343, 573), (292, 581), (244, 575), (195, 561), (150, 535),
     (112, 505), (84, 466), (65, 420), (53, 375), (50, 327), (60, 281),
     (79, 236), (107, 195), (143, 163), (183, 137), (231, 116)),
    ((850, 126), (901, 132), (948, 149), (990, 174), (1025, 212), (1053, 259),
     (1067, 311), (1069, 364), (1060, 423), (1040, 473), (1006, 520),
     (965, 555), (912, 582), (853, 599), (805, 595), (755, 582), (709, 556),
     (671, 517), (643, 473), (624, 424), (616, 377), (618, 331), (630, 284),
     (654, 238), (690, 196), (734, 163), (790, 137)),
)

Y = np.array([.2126, .7152, .0722], dtype=np.float32)
TARGETS = {
    "olive": (108, 110, 75),
    "soft-olive": (112, 113, 101),
    "near-neutral": (112, 111, 109),
    "lilac-gray": (114, 109, 116),
}


def linear(rgb):
    s = np.asarray(rgb, dtype=np.float32) / 255
    return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)


def encode(rgb):
    v = np.clip(rgb, 0, 1)
    s = np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055)
    return np.rint(s * 255).astype(np.uint8)


def ramp(lo, hi, value):
    u = np.clip((value - lo) / (hi - lo), 0, 1)
    return u * u * (3 - 2 * u)


def light_gains():
    warm = np.array((.82, .56, .25), dtype=np.float32)
    cool = np.array((.285, .72, .87), dtype=np.float32)
    anchor = linear(TARGETS["near-neutral"])
    cool *= ((anchor / cool) @ Y) / ((anchor / warm) @ Y)
    return np.stack((warm, cool))


def prepare(rgb, gains):
    h, w = rgb.shape[:2]
    y, x = np.mgrid[:h, :w]
    source = linear(rgb)
    paper = np.median(source[65:91, 154:252].reshape(-1, 3), axis=0)
    white_balance = (paper @ Y) / paper
    source = (source * white_balance).clip(0, 1)
    source_luminance = source @ Y
    headroom = 1 / max(float((linear(target) / gains).max()) for target in TARGETS.values())
    coefficient = ramp(-30, 30, x - 563 - .355 * (y - 352))
    field = gains[0] + coefficient[..., None] * (gains[1] - gains[0])

    masks, luma = [], []
    for (cx, cy), polygon in zip(CENTERS, OUTLINES):
        mask = Image.new("L", (w, h))
        ImageDraw.Draw(mask).polygon(polygon, fill=255)
        face = np.asarray(mask) != 0
        radius = np.hypot(x - cx, y - cy)
        core = radius <= CORE_RADIUS
        assert np.all(face[core])
        alpha = ramp(0, 10, distance_transform_edt(face))
        masks.append((alpha, core, radius))
        center_luma = np.median(source_luminance[radius < 70])
        luma.append(source_luminance / center_luma)

    shared = np.minimum(luma[0], headroom)
    (ax, ay), (bx, by) = CENTERS
    # Transfer the SDXL-generated microtexture only inside the two matte interiors.
    for index, texture in enumerate((shared, np.roll(shared, (by - ay, bx - ax), axis=(0, 1)))):
        strength = ramp(CORE_RADIUS + 31, CORE_RADIUS, masks[index][2])
        luma[index] = luma[index] + strength * (texture - luma[index])
    return source, field, masks, luma


def render(source, field, masks, luma, gains, rgb):
    target = linear(rgb)
    material = target / gains
    neutral = source.copy()
    for index, ((alpha, _, _), radiance) in enumerate(zip(masks, luma)):
        colored = np.clip(radiance[..., None] * material[index], 0, 1)
        neutral += alpha[..., None] * (colored - neutral)
    observed = neutral * field
    shared = luma[0][masks[0][1], None] * target
    for _, core, _ in masks:
        assert np.allclose(observed[core], shared, atol=1e-7)
        # Quantize the algebraically identical core once to avoid half-step rounding differences.
        observed[core] = shared
    image = encode(observed)
    a, b = (image[core] for _, core, _ in masks)
    if not np.array_equal(a, b):
        raise ValueError(f"Core mismatch for {rgb}: {np.abs(a.astype(int)-b).max()} levels")
    return image, encode(neutral), material


def save(out, preferred):
    rgb = np.asarray(Image.open(out / f"source-{SOURCE}.png").convert("RGB"))
    gains = light_gains()
    source, field, masks, luma = prepare(rgb, gains)
    blank = np.ones(rgb.shape[:2], dtype=bool)
    for alpha, _, _ in masks:
        blank &= alpha == 0
    comparison = Image.new("RGB", (1172, 754), (29, 29, 28))
    metrics = {
        "sdxl_source_seed": SOURCE,
        "chosen_palette": preferred,
        "linear_light_gains": gains.astype(float).round(5).tolist(),
        "white_witness_srgb": encode(gains).tolist(),
        "core_centers": CENTERS,
        "core_radius": CORE_RADIUS,
        "trials": {},
    }
    common_context = None
    for index, (name, target) in enumerate(TARGETS.items()):
        image, neutral, material = render(source, field, masks, luma, gains, target)
        if common_context is None:
            common_context = image[blank]
        assert np.array_equal(common_context, image[blank])
        _, core, _ = masks[0]
        target_L = 116 * np.cbrt(material @ Y) - 16
        assert abs(target_L[0] - target_L[1]) < 1.2
        metrics["trials"][name] = {
            "design_srgb": target,
            "measured_core_mean_srgb": image[core].mean(axis=0).round(2).tolist(),
            "equal_pixels_per_target": int(core.sum()),
            "max_core_difference": 0,
            "neutral_reflectance_srgb": encode(material).tolist(),
            "neutral_material_Lstar": target_L.astype(float).round(2).tolist(),
        }
        frame = Image.fromarray(image)
        frame.save(out / f"variant-{name}.png")
        comparison.paste(frame.resize((576, 352), Image.Resampling.LANCZOS),
                         ((index % 2) * 596, (index // 2) * 378))
        if name == preferred:
            frame.save(out / "two-colors.png")
            Image.fromarray(neutral).save(out / "neutral-light-model.png")
            cover = np.full_like(image, 132)
            for _, inner, _ in masks:
                cover[inner] = image[inner]
            Image.fromarray(cover).save(out / "surroundings-hidden.png")
    draw = ImageDraw.Draw(comparison)
    for index in range(len(TARGETS)):
        draw.text(((index % 2) * 596 + 12, (index // 2) * 378 + 358),
                  str(index + 1), fill=(229, 227, 223))
    comparison.save(out / "palette-review.png")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--pick", choices=TARGETS, default="lilac-gray")
    args = parser.parse_args()
    save(args.out, args.pick)
