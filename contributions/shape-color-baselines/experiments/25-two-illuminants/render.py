"""Render a shared workbench lit by two complementary illuminants."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SIZE = (1152, 704)
CENTERS = ((354, 390), (798, 390))
RADIUS = 68
PALETTES = {
    "olive": ((108, 110, 75), ((120, 145, 184), (200, 129, 82))),
    "warm-gray": ((114, 112, 106), ((127, 151, 214), (209, 128, 117))),
}


def linear(rgb):
    s = np.asarray(rgb, dtype=np.float32) / 255
    return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)


def encode(rgb):
    a = np.clip(rgb, 0, 1)
    s = np.where(a <= .0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - .055)
    w, h = SIZE
    s = s.reshape(h, 2, w, 2, 3).mean(axis=(1, 3))
    return np.rint(s * 255).astype(np.uint8)


def ramp(lo, hi, value):
    t = np.clip((value - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def rectangle(x, y, cx, cy, hw, hh, corner=3, angle=0):
    u, v = x - cx, y - cy
    c, s = np.cos(angle), np.sin(angle)
    a = abs(c * u + s * v) - hw + corner
    b = abs(c * v - s * u) - hh + corner
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - corner


def paint(out, mask, pigment, shade=None):
    color = linear(pigment)
    out[mask] = color if shade is None else color * shade[mask, None]


def master_surface(x, y, use_mounts):
    rng = np.random.default_rng(1729)
    fine = rng.normal(0, .025, x.shape).astype(np.float32)
    weave = .012 * np.cos(x * 2.08) * np.sin(y * 1.95)
    waviness = .018 * np.sin(.068 * x + .025 * y + np.sin(.039 * y))
    grain = fine + weave + waviness
    shade = .89 + .13 * np.cos((y - 354) / 410) - .095 * ((x - 576) / 590) ** 2
    wood = (1 + grain * .53 + .027 * np.cos(.27 * y + .24 * np.sin(.035 * x))) * shade
    paper_edge = rectangle(x, y, 574, 378, 477, 228, 11, -.032)
    soft_shadow = rectangle(x, y, 577, 393, 482, 230, 13, -.032)
    wood *= 1 - .50 * np.exp(-np.maximum(soft_shadow, 0) / 21)
    mat = wood[..., None] * linear((104, 105, 102))
    page_shade = shade * (1 + .19 * grain + .022 * np.sin(.028 * y + np.sin(.008 * x)))
    page_shade *= 1 - .078 * np.exp(-((paper_edge + 4) / 2.5) ** 2)
    paint(mat, paper_edge <= 0, (242, 242, 236), page_shade)

    # Three unbroken material strips make the two lighting regions legible.
    tilt_y = y + .032 * (x - 574)
    band_start, band_end = 122, 1022
    inside_strip = (x > band_start) & (x < band_end)
    bounds = (
        (224, 243, (200, 168, 146)),
        (249, 270, (187, 190, 194)),
        (276, 297, (158, 164, 133)),
    )
    for top, bottom, pigment in bounds:
        mask = (tilt_y > top) & (tilt_y < bottom) & inside_strip
        paint(mat, mask, pigment, page_shade)
    ticks = (np.abs((x - 140) % 22 - 11) < .9) & (tilt_y > 215) & (tilt_y < 223) & inside_strip
    paint(mat, ticks, (108, 107, 103), page_shade)

    # The same folded matte cotton runs across the two lights at the foot.
    cloth = rectangle(x, y, 583, 534, 463, 33, 7, .023)
    fold_axis = y - 536 - .023 * (x - 583)
    cloth_shadow = rectangle(x, y, 585, 539, 463, 36, 8, .023)
    mat *= (1 - .24 * np.exp(-np.maximum(cloth_shadow, 0) / 7))[..., None]
    creases = .95 + .11 * np.sin(fold_axis / 10 + .003 * x)
    creases += .065 * np.sin(fold_axis / 3 + .014 * x) + grain * .36
    paint(mat, cloth < 0, (210, 213, 209), creases * shade)
    hems = (cloth < 0) & (cloth > -5) & (np.sin(x * 1.68 + y * 1.23) > .4)
    mat[hems] *= .83

    # Two identical material charts provide white, charcoal, and colored references near each sample.
    row = ((225, 224, 217), (88, 90, 94), (172, 100, 80), (125, 153, 133))
    for cx, cy in CENTERS:
        if use_mounts:
            mount = rectangle(x, y, cx, cy, 109, 79, 4, -.011)
            paint(mat, mount < 0, (158, 154, 150), shade * (1 + .24 * grain))
        for idx, pigment in enumerate(row):
            tile_x = cx - 89 + idx * 59
            tile = rectangle(x, y, tile_x, 482, 25, 16, 2, -.032)
            tile_cast = rectangle(x, y, tile_x + 1, 485, 24, 17, 2, -.032)
            mat *= (1 - .12 * np.exp(-np.maximum(tile_cast, 0) / 4))[..., None]
            paint(mat, tile < 0, pigment, shade * (1 + .24 * grain))
    return mat


def specimen(x, y, cx, cy):
    u, v = x - cx, y - cy
    r = np.hypot(u / RADIUS, v / (RADIUS - 4))
    foot = np.hypot((u - 1) / RADIUS, (v - 5) / (RADIUS - 4))
    shade = 1 - .050 * v / RADIUS + .021 * u / RADIUS
    shade -= .264 * ramp(.78, 1.01, r) * (1 + .21 * v / RADIUS)
    # Shared matte relief and grain. No white specular spot sits on the subject.
    speck = np.sin(u * 2.39 + v * 4.21) * np.sin(v * 3.08 - u * 1.23)
    shade += .018 * speck + .010 * np.sin(u * .39 + .28 * v) * np.cos(v * .42)
    stamped_line = v + 5 * np.sin(u / 26)
    stamp = np.exp(-((stamped_line - 20) / .7) ** 2) * ramp(47, 39, np.abs(u))
    shade -= .045 * stamp
    stamp_lip = np.exp(-((stamped_line - 19) / .68) ** 2) * ramp(47, 39, np.abs(u))
    shade += .022 * stamp_lip
    return r < 1, foot < 1, shade


def render(target, materials, use_mounts):
    w, h = SIZE
    y, x = np.mgrid[:h * 2, :w * 2].astype(np.float32)
    y, x = (y + .5) / 2, (x + .5) / 2
    neutral = master_surface(x, y, use_mounts)
    material = linear(materials)
    gains = linear(target) / material
    split = x - (575 + .149 * (y - 357))
    blend = ramp(-46, 46, split)
    light = gains[0] + blend[..., None] * (gains[1] - gains[0])
    # A dim uncolored region outside both light fields frames the color change.
    envelope = ramp(12, 183, y - .10 * (x - 576)) * ramp(715, 637, y + .065 * (x - 576))
    light = .19 + envelope[..., None] * (light - .19)
    for cx, cy in CENTERS:
        shadow_r = np.hypot((x - cx - 6) / RADIUS, (y - cy - 10) / (RADIUS - 4))
        neutral *= (1 - .56 * np.exp(-np.maximum(shadow_r - .94, 0) * 10.5))[..., None]

    colored_surface = neutral * light
    for index, (cx, cy) in enumerate(CENTERS):
        face, foot, shade = specimen(x, y, cx, cy)
        paint(neutral, foot, materials[index], shade * .53)
        paint(neutral, face, materials[index], shade)
        colored_surface[foot | face] = neutral[foot | face] * light[foot | face]
    return encode(colored_surface), encode(neutral), gains


def labels(image):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    font_file = fonts / "bahnschrift.ttf"
    font = ImageFont.truetype(str(font_file), 16) if font_file.is_file() else ImageFont.load_default(size=16)
    draw = ImageDraw.Draw(image)
    for (x, y), label, ink in zip(CENTERS, "AB", ((79, 64, 41), (50, 70, 81))):
        draw.text((x, y - 78), label, fill=ink, font=font, anchor="mm")


def verify(arr):
    (xa, ya), (xb, yb) = CENTERS
    half = 55
    yy, xx = np.mgrid[-half:half, -half:half]
    disk = (xx / half) ** 2 + (yy / half) ** 2 <= 1
    a = arr[ya-half:ya+half, xa-half:xa+half]
    b = arr[yb-half:yb+half, xb-half:xb+half]
    if not np.array_equal(a[disk], b[disk]):
        raise ValueError(f"Mismatch across {np.count_nonzero(np.any(a[disk] != b[disk],axis=1))} probe pixels")
    mean = a[disk].mean(axis=0).round(2)
    return int(disk.sum()), mean.tolist()


def reveal(arr):
    bg = np.full_like(arr, 133)
    y, x = np.ogrid[:SIZE[1], :SIZE[0]]
    for cx, cy in CENTERS:
        disk = (x - cx) ** 2 + (y - cy) ** 2 < 54 ** 2
        bg[disk] = arr[disk]
    return Image.fromarray(bg)


def save(out, palette, use_mounts):
    out.mkdir(parents=True, exist_ok=True)
    target, materials = PALETTES[palette]
    arr, relit, gains = render(target, materials, use_mounts)
    count, center_rgb = verify(arr)
    hero = Image.fromarray(arr)
    labels(hero)
    hero.save(out / "two-lights.png")
    reveal(arr).save(out / "surroundings-hidden.png")
    neutral = Image.fromarray(relit)
    labels(neutral)
    neutral.save(out / "neutral-render.png")
    luminance = linear(materials) @ np.array([.2126, .7152, .0722])
    result = {
        "matched_sample_centers": CENTERS,
        "matched_pixels_per_sample": count,
        "maximum_rgb_difference": 0,
        "palette": palette,
        "mounts": use_mounts,
        "design_output_srgb": target,
        "matched_disk_mean_srgb": center_rgb,
        "neutral_material_srgb": materials,
        "neutral_material_Lstar": (116 * np.cbrt(luminance) - 16).round(3).tolist(),
        "linear_light_gains": gains.round(5).tolist(),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--palette", choices=PALETTES, default="olive")
    parser.add_argument("--mounts", action="store_true")
    args = parser.parse_args()
    save(args.out, args.palette, args.mounts)
