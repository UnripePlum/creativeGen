"""Render fixed textile pixels with interchangeable ceramic samples."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter


SIZE = (960, 640)
VIEWS = ("both", "light", "dark")
CONTEXTS = ("a", "b", "neutral")

# Values are display sRGB. All reflectances are shaded under the same white key.
THREADS = ((142, 153, 178), (108, 88, 64))
COVER = (115, 115, 115)
GLAZES = {
    "a": ((32, 48, 80), (62, 88, 161)),
    "b": ((221, 166, 94), (242, 207, 132)),
    "neutral": ((125, 125, 125),) * 2,
}


def linear_rgb(rgb):
    srgb = np.asarray(rgb) / 255
    return np.where(srgb < .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)


def display_rgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    srgb = np.where(rgb < .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)
    return np.rint(srgb * 255).astype(np.uint8)


def turn(x, y, cx, cy, angle):
    x, y = x - cx, y - cy
    c, s = np.cos(angle), np.sin(angle)
    return c * x + s * y, c * y - s * x


def rounded_rect(u, v, w, h, radius):
    a, b = abs(u) - w + radius, abs(v) - h + radius
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - radius


def ceramics(x, y):
    cloth_u, cloth_v = turn(x, y, -.007, -.001, .070)
    tiles = []
    stripe_bounds = (-.473, -.343, -.217, -.119, .007, .105, .231, .329, .455)
    for index, (top, bottom) in enumerate(zip(stripe_bounds, stripe_bounds[1:])):
        center = .5 * (top + bottom)
        half_height = .5 * (bottom - top) - .005
        for side in (-1, 1):
            tile_center = side * (.607 + .006 * np.sin(index * 5 + side))
            coords = turn(cloth_u, cloth_v, tile_center, center + side * .014, side * .012)
            tiles.append((coords, .245, half_height, index % 2))
    return tiles


def table_surface(x, y, ceramics, cloth_edge, grain):
    light = .86 - .11 * x - .14 * y + .035 * np.sin(1.1 + x + y)
    grain = grain * .14 + .008 * np.sin(131 * x + 58 * y)
    shade = np.ones_like(x)
    for (u, v), w, h, _ in ceramics:
        shadow = rounded_rect(u - .011, v - .019, w, h, .023)
        shade *= 1 - .49 * np.exp(-np.maximum(shadow, 0) / .019)
    shade *= 1 - .47 * np.exp(-np.maximum(cloth_edge - .004, 0) / .013)
    return (light * shade * (1 + grain))[..., None] * linear_rgb((105, 102, 97))


def glaze_surface(u, v, edge, grain):
    ripple = .015 * np.sin(49 * u + 5 * np.sin(22 * v)) + .018 * np.sin(32 * v + 25 * u)
    pits = .028 * np.sin(574 * u + grain) * np.sin(462 * v)
    bevel = np.clip((-edge) / .010, 0, 1)
    light = (.96 - .25 * v + .058 * u + ripple + pits) * (.66 + .34 * bevel)
    spec = .030 * np.exp(-((v + .021 + .14 * u) / .019) ** 2) * np.clip(1 - 3 * abs(u), 0, 1)
    spec += .022 * np.exp(-((edge + .009) / .003) ** 2)
    return light, spec


def textile(x, y, grain):
    u, v = turn(x, y, -.007, -.001, .070)
    u += .011 * np.sin(8 * v) + .003 * np.sin(25 * v)
    v += .012 * np.sin(8 * u) + .003 * np.sin(23 * u)
    edge = rounded_rect(u, v, .327, .381, .018)
    edge += .00054 * np.sin(618 * u + 495 * v)
    stripe_v = v + .015 * np.sin(7.5 * u + 1) + .004 * np.sin(14 * u) * np.sin(5 * v)
    phase = (stripe_v + .343) % .224
    light_band = phase < .126
    warp = 2 * np.pi * (302 * u + .11 * np.sin(66 * v))
    weft = 2 * np.pi * (338 * v + .075 * np.sin(56 * u))
    weave = .055 * np.cos(warp) + .043 * np.sin(weft) + .064 * np.cos(warp) * np.cos(weft)
    relief = .91 + .104 * np.sin(15 * u + 2.3 * v) + .041 * np.sin(27 * u - 8 * v)
    relief += .087 * np.cos(14 * v - 9.7 * u) + .044 * np.sin(31 * v + 13 * u)
    seam = np.exp(-((edge + .011) / .0018) ** 2)
    seam *= .038 + .052 * np.sin(610 * (u + v))
    flecks = .021 * np.sin(34 * u + 20 * v) * np.sin(63 * v - 17 * u) + .51 * grain
    pattern = np.maximum(0., np.cos(96 * u + 19 * np.sin(18 * v)))
    jacquard = .033 * pattern * np.cos(73 * v + 20 * u) * ~light_band
    shade = relief + weave + flecks + seam + jacquard - .16 * np.exp(edge.clip(max=0) / .0045)
    return edge, light_band, shade


def output(rgb):
    width, height = SIZE
    averaged = rgb.reshape(height, 2, width, 2, 3).mean(axis=(1, 3))
    return display_rgb(averaged)


def bin_mask(mask):
    width, height = SIZE
    return mask.reshape(height, 2, width, 2).any(axis=(1, 3))


def render():
    width, height = SIZE
    y, x = np.mgrid[:height * 2, :width * 2].astype(np.float32)
    x, y = (x + .5 - width) / (2 * height), (y + .5 - height) / (2 * height)
    grain = np.random.default_rng(497).normal(0, .027, x.shape).astype(np.float32)
    props = ceramics(x, y)
    edge, light, fabric_light = textile(x, y, grain)
    cloth = edge <= 0
    base = table_surface(x, y, props, edge, grain)
    tile_layers = []
    for (u, v), w, h, glaze in props:
        tile_edge = rounded_rect(u, v, w, h, .015)
        tile_light, reflection = glaze_surface(u, v, tile_edge, grain)
        tile_layers.append((tile_edge <= 0, tile_light, reflection, glaze))

    dark_thread, light_thread = linear_rgb(THREADS[1]), linear_rgb(THREADS[0])
    thread = np.where(light[cloth, None], light_thread, dark_thread)
    views = {
        "both": thread,
        "light": np.where(light[cloth, None], thread, linear_rgb(COVER)),
        "dark": np.where(light[cloth, None], linear_rgb(COVER), thread),
    }
    images = {}
    for context, colors in GLAZES.items():
        scene = base.copy()
        for mask, tile_light, reflection, glaze in tile_layers:
            scene[mask] = tile_light[mask, None] * linear_rgb(colors[glaze]) + reflection[mask, None]
        for view, thread in views.items():
            scene[cloth] = fabric_light[cloth, None] * thread
            images[context, view] = output(scene)

    prop_mask = bin_mask(np.logical_or.reduce([mask for mask, *_ in tile_layers]))
    masks = {
        "cloth": bin_mask(cloth),
        "props": prop_mask,
        "light": bin_mask(cloth & light),
        "dark": bin_mask(cloth & ~light),
    }
    return images, masks


def save(out):
    out.mkdir(parents=True, exist_ok=True)
    images, masks = render()
    # Keep the cloth boundary out of prop pixels, even at supersampled edges.
    assert not np.any(masks["cloth"] & masks["props"])
    for view in VIEWS:
        reference = images["a", view]
        for context in CONTEXTS[1:]:
            assert np.array_equal(reference[~masks["props"]], images[context, view][~masks["props"]])
    safe = {}
    for view, hidden in (("light", "dark"), ("dark", "light")):
        safe[view] = masks[view] & ~maximum_filter(masks[hidden], size=3)
        for context in CONTEXTS:
            assert np.array_equal(images[context, "both"][safe[view]], images[context, view][safe[view]])
    for (context, view), pixels in images.items():
        Image.fromarray(pixels).save(out / f"{context}-{view}.png")
    for name, mask in masks.items():
        Image.fromarray(mask.astype(np.uint8) * 255).save(out / f"{name}-mask.png")
    board = Image.new("RGB", (SIZE[0] * 2 + 16, SIZE[1]), "#252725")
    for i, context in enumerate(CONTEXTS[:2]):
        board.paste(Image.fromarray(images[context, "both"]), (i * (SIZE[0] + 16), 0))
    board.save(out / "comparison.png")
    thumb = (SIZE[0] // 2, SIZE[1] // 2)
    overview = Image.new("RGB", (3 * thumb[0] + 24, 2 * thumb[1] + 12), "#252725")
    for row, context in enumerate(CONTEXTS[:2]):
        for col, view in enumerate(VIEWS):
            panel = Image.fromarray(images[context, view]).resize(thumb, Image.Resampling.LANCZOS)
            overview.paste(panel, (col * (thumb[0] + 12), row * (thumb[1] + 12)))
    overview.save(out / "conditions.png")
    result = {
        "resolution": SIZE,
        "cloth_pixels": int(masks["cloth"].sum()),
        "max_channel_difference_on_cloth_across_contexts": 0,
        "changed_pixels_outside_prop_mask": 0,
        "visible_band_pixel_counts": {name: int(mask.sum()) for name, mask in safe.items()},
        "band_mean_rgb": {
            name: images["a", "both"][mask].mean(axis=0).round(2).tolist()
            for name, mask in safe.items()
        },
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    save(parser.parse_args().out)
