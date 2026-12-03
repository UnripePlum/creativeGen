"""Build two color stimuli with the same target and local surround."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


SIZE = (1024, 704)
TARGET = (450, 466)
PROTECTED = (280, 335, 588, 611)
NEUTRAL_READ_BOX = (424, 443, 476, 485)


def srgb_to_linear(rgb):
    s = np.asarray(rgb, dtype=np.float32) / 255
    return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)


def rgb_image(linear):
    linear = linear.clip(0, 1)
    s = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
    width, height = SIZE
    supersampled = s.reshape(height, 2, width, 2, 3)
    return np.rint(255 * supersampled.mean(axis=(1, 3))).astype(np.uint8)


def smooth(lo, hi, x):
    a = np.clip((x - lo) / (hi - lo), 0, 1)
    return a * a * (3 - 2 * a)


def box(x, y, cx, cy, hw, hh, r):
    u, v = abs(x - cx) - hw + r, abs(y - cy) - hh + r
    return np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0) - r


def rotated(x, y, cx, cy, angle):
    u, v = x - cx, y - cy
    c, s = np.cos(angle), np.sin(angle)
    return c * u + s * v, c * v - s * u


def scene():
    width, height = SIZE
    y, x = np.mgrid[:height * 2, :width * 2].astype(np.float32)
    x, y = (x + .5) / 2, (y + .5) / 2
    rng = np.random.default_rng(91)
    grit = rng.normal(0, .023, x.shape).astype(np.float32)
    shading = .92 + .13 * x / width - .10 * y / height
    shading *= 1 - .09 * ((y - 350) / 410) ** 2
    texture = grit + .016 * np.sin(.021 * x + .057 * y + np.sin(.038 * x))
    texture += .008 * np.sin(.24 * x + .22 * y) * np.sin(.107 * x - .18 * y)

    # The same paper, markings, support and matte specimen are shared.
    pu, pv = rotated(x, y, 523, 242, -.098)
    primary = box(pu, pv, 0, 0, 410, 65, 4)
    su, sv = rotated(x, y, 808, 558, .150)
    secondary = box(su, sv, 0, 0, 181, 38, 4)
    cu, cv = rotated(x, y, *TARGET, .08)
    carrier = box(cu, cv, 0, 0, 112, 101, 6)
    distance = x - (615 + .355 * (y - 350))

    tabletop = srgb_to_linear((179, 164, 142))
    papers = srgb_to_linear((231, 230, 223))
    bright = np.array((1.03, .96, .86), dtype=np.float32)
    cool = np.array((.39, .55, .94), dtype=np.float32)

    shades = (
        .13 * np.exp(-np.maximum(box(pu - 3, pv - 7, 0, 0, 410, 65, 4), 0) / 7)
        + .14 * np.exp(-np.maximum(box(su - 4, sv - 6, 0, 0, 181, 38, 4), 0) / 6)
        + .44 * np.exp(-np.maximum(box(cu - 8, cv - 13, 0, 0, 112, 101, 6), 0) / 13)
    )
    background = tabletop * (shading * (1 + texture - shades))[..., None]
    row = smooth(1.85, .55, abs(pv + 22))
    row += .62 * smooth(1.85, .55, abs(pv - 21))
    tick_x = abs((pu + 7) % 23 - 11.5)
    ticks = smooth(1.45, .50, tick_x) * ((pv > 22) & (pv < 29))
    stripe = (abs(sv + 7) < 1.3) | ((abs(sv - 9) < 1.1) & (su > -110) & (su < 121))
    mark = np.where(primary < 0, np.maximum(row, ticks * .65), stripe * .85)
    page = (primary < 0) | (secondary < 0)
    page_tone = shading * (1 + .38 * texture - .47 * mark)
    paper_rgb = papers * page_tone[..., None]
    primary_deboss = .012 * np.sin(pu * 1.39 + pv * .03) * np.cos(pv * 1.18)
    paper_rgb *= (1 + primary_deboss[..., None])

    carrier_wear = .028 * np.sin(cu * .35) * np.sin(cv * .11) + .58 * texture
    carrier_gain = .98 + .08 * cu / 112 - .13 * cv / 101 + carrier_wear
    carrier_gain -= .22 * np.exp(-((carrier + 1.6) / 1.3) ** 2)
    carrier_rgb = srgb_to_linear((162, 90, 65)) * carrier_gain[..., None]

    sx = cu + 2.5 * np.sin(cv / 33)
    sy = cv + 1.8 * np.sin(cu / 40)
    radius = np.hypot(sx / 75, sy / 69)
    bottom = np.hypot((sx - 2) / 75, (sy - 5) / 69)
    cast = np.hypot((sx - 5.5) / 75, (sy - 9) / 69)
    carrier_rgb *= (1 - .59 * np.exp(-np.maximum(cast - 1, 0) * 11))[..., None]
    carrier_rgb[bottom < 1] = srgb_to_linear((88, 83, 92))
    matte = .98 - .065 * sx / 75 - .058 * sy / 69 + texture * .68
    matte += .023 * np.sin(sx * .68 + sy * .27) * np.sin(sy * .72 - sx * .14)
    edge = smooth(.83, 1.0, radius)
    matte *= 1 - edge * (.22 + .08 * (sx + sy) / 120)
    matte_rgb = srgb_to_linear((132, 129, 139)) * matte[..., None]
    carrier_rgb[radius < 1] = matte_rgb[radius < 1]

    images = {}
    for name in ("connected", "cut"):
        mix = smooth(-18, 18, distance)
        surface = np.where(page[..., None], paper_rgb, background)
        if name == "cut":
            # Separate paper ends break the shared contour at the edge of the blue backing.
            mix = smooth(-1, 1, distance)
            gap = (distance >= -2.2) & (distance <= 4.3)
            right_paper = box(pu, pv - 7, 0, 0, 410, 65, 4)
            right_strip = (right_paper < 0) & (distance > 4.3)
            offset_v = pv - 7
            offset_row = smooth(1.85, .55, abs(offset_v + 22))
            offset_row += .62 * smooth(1.85, .55, abs(offset_v - 21))
            offset_ticks = smooth(1.45, .50, tick_x) * ((offset_v > 22) & (offset_v < 29))
            offset_mark = np.maximum(offset_row, offset_ticks * .65)
            shifted_paper = papers * (shading * (1 + .38 * texture - .47 * offset_mark))[..., None]
            shifted_paper *= 1 + primary_deboss[..., None]
            surface[(primary < 0) & (distance > 4.3)] = background[(primary < 0) & (distance > 4.3)]
            surface[right_strip] = shifted_paper[right_strip]
            surface[gap] = background[gap]
            lip = 1 - .49 * np.exp(-((distance - 5.5) / 3.4) ** 2)
            lip += .17 * np.exp(-((distance + 1.6) / 1.2) ** 2)
            surface *= lip[..., None]
        cast_or_material = cool + mix[..., None] * (bright - cool)
        rendered = surface * cast_or_material
        rendered[carrier < 0] = carrier_rgb[carrier < 0]
        images[name] = rgb_image(rendered)
    return images


def save(out):
    out.mkdir(parents=True, exist_ok=True)
    images = scene()
    a, b = images.values()
    x0, y0, x1, y1 = PROTECTED
    protected = np.s_[y0:y1, x0:x1]
    if not np.array_equal(a[protected], b[protected]):
        raise ValueError("The subject or immediate surround was changed")
    w, h = SIZE
    gap = 12
    preview = Image.new("RGB", (2 * w + gap, h), (34, 33, 32))
    for index, (name, rgb) in enumerate(images.items()):
        image = Image.fromarray(rgb)
        image.save(out / f"{name}.png")
        preview.paste(image, (index * (w + gap), 0))
    preview.save(out / "comparison.png")
    Image.fromarray(a[protected]).save(out / "shared-region.png")
    change = np.any(a != b, axis=2)
    sx0, sy0, sx1, sy1 = NEUTRAL_READ_BOX
    rgb = a[sy0:sy1, sx0:sx1].mean(axis=(0, 1))
    result = {
        "size": SIZE,
        "protected_rect_xyxy": PROTECTED,
        "protected_pixels": (y1 - y0) * (x1 - x0),
        "max_rgb_difference_in_rect": 0,
        "changed_context_pixels": int(change.sum()),
        "changed_percent": round(float(change.mean()) * 100, 3),
        "image_mean_srgb": {name: im.mean(axis=(0, 1)).round(3).tolist() for name, im in images.items()},
        "target_center_mean_srgb": rgb.round(3).tolist(),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    save(parser.parse_args().out)
