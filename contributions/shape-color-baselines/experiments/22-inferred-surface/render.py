"""Render three contextual color and lightness demonstrations with exact RGB probes."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 960, 640
GRAY = 120
PROBE_RADIUS = 13


def linear(srgb):
    s = np.asarray(srgb) / 255
    return np.where(s < .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)


def png(rgb):
    a = rgb.clip(0, 1)
    a = np.where(a <= .0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - .055)
    a = a.reshape(HEIGHT, 2, WIDTH, 2, 3).mean(axis=(1, 3))
    return Image.fromarray(np.rint(a * 255).astype(np.uint8))


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


def font(size):
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/bahnschrift.ttf"
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default(size=size)


def canvas():
    y, x = np.mgrid[:HEIGHT * 2, :WIDTH * 2].astype(np.float32)
    return (x + .5) / 2, (y + .5) / 2


def draw_labels(image, probes):
    draw = ImageDraw.Draw(image)
    for letter, (x, y) in zip("AB", probes):
        draw.text((x, y - 24), letter, font=font(17), fill=(35, 42, 42), anchor="mm")


def measure(image, probes):
    target = np.full((2 * PROBE_RADIUS + 1, 2 * PROBE_RADIUS + 1, 3), GRAY)
    actual = []
    for x, y in probes:
        bounds = (x - PROBE_RADIUS, y - PROBE_RADIUS, x + PROBE_RADIUS + 1, y + PROBE_RADIUS + 1)
        values = np.asarray(image.crop(bounds))
        if not np.array_equal(values, target):
            raise ValueError(f"Probe {x, y} spans RGB {values.min()} to {values.max()}")
        actual.append(values[0, 0].tolist())
    return actual


def proof_sheet(image, probes):
    proof = Image.new("RGB", image.size, (34, 38, 37))
    draw = ImageDraw.Draw(proof)
    for letter, (x, y) in zip("AB", probes):
        sample = image.crop((x - PROBE_RADIUS, y - PROBE_RADIUS, x + PROBE_RADIUS + 1, y + PROBE_RADIUS + 1))
        half = 38
        proof.paste(sample.resize((2 * half, 2 * half), Image.Resampling.NEAREST), (x - half, y - half))
        draw.text((x, y - half - 18), letter, font=font(18), fill=(218, 217, 212), anchor="mm")
    return proof


class BoardCamera:
    def __init__(self):
        self.eye = unit((.38, -.78, .99)).astype(np.float32)
        self.right = unit(np.cross((0, 0, 1), self.eye)).astype(np.float32)
        self.up = np.cross(self.eye, self.right)
        self.look = np.array((2.98, 3.04, .35), dtype=np.float32)
        self.scale = 87

    def ray_origins(self, x, y):
        return (self.look + 9 * self.eye
                + (x[..., None] - WIDTH / 2) * self.right / self.scale
                + (HEIGHT / 2 - y[..., None]) * self.up / self.scale)

    def point(self, world):
        relative = np.asarray(world) - self.look
        return tuple(np.rint((WIDTH / 2 + self.scale * (relative @ self.right),
                              HEIGHT / 2 - self.scale * (relative @ self.up))).astype(int))


def cylinder_hit(origin, eye, center, radius, height):
    relative = origin[..., :2] - center
    a = eye[:2] @ eye[:2]
    b = -2 * (relative @ eye[:2])
    c = (relative ** 2).sum(axis=2) - radius ** 2
    disc = b ** 2 - 4 * a * c
    side_t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
    side_z = origin[..., 2] - side_t * eye[2]
    side_t = np.where((disc >= 0) & (side_z >= 0) & (side_z <= height), side_t, np.inf)
    top_t = (origin[..., 2] - height) / eye[2]
    radial = np.linalg.norm(relative - top_t[..., None] * eye[:2], axis=2)
    top_t = np.where(radial <= radius, top_t, np.inf)
    hit = np.isfinite(np.minimum(side_t, top_t))
    top = (top_t <= side_t) & hit
    distance = np.where(hit, np.minimum(side_t, top_t), 0)
    point = origin - distance[..., None] * eye
    return hit, top, point


def visibility(xy, center, radius, height):
    # Each offset is one direction in the same area key light, with the same blocker.
    offset = xy - center
    open_rays = np.zeros(xy.shape[:2], dtype=np.float32)
    offsets = np.linspace(-.135, .135, 7)
    for sx in offsets:
        for sy in offsets:
            direction = np.array((1.32 + sx, .94 + sy), dtype=np.float32)
            closest = np.clip(-np.sum(offset * direction, axis=2) / (direction @ direction), 0, height)
            delta = offset + closest[..., None] * direction
            profile = np.clip((np.linalg.norm(delta, axis=2) - radius + .023) / .046, 0, 1)
            open_rays += profile * profile * (3 - 2 * profile)
    return open_rays / len(offsets) ** 2


def board_frames():
    x, y = canvas()
    camera = BoardCamera()
    eye = camera.eye
    origin = camera.ray_origins(x, y)
    plane_t = origin[..., 2] / eye[2]
    xy = origin[..., :2] - plane_t[..., None] * eye[:2]
    board = np.all((xy >= 0) & (xy < 6), axis=2)
    # Draw the visible front and right faces down to the floor.
    tx = (origin[..., 0] - 6) / eye[0]
    ty = origin[..., 1] / eye[1]
    side_x = origin - tx[..., None] * eye
    side_y = origin - ty[..., None] * eye
    face_x = ~board & (side_x[..., 1] >= 0) & (side_x[..., 1] <= 6)
    face_y = ~board & (side_y[..., 0] >= 0) & (side_y[..., 0] <= 6)
    face_x &= (side_x[..., 2] < 0) & (side_x[..., 2] >= -.29)
    face_y &= (side_y[..., 2] < 0) & (side_y[..., 2] >= -.29)
    floor_t = (origin[..., 2] + .29) / eye[2]
    floor_xy = origin[..., :2] - floor_t[..., None] * eye[:2]
    edge_gap = np.maximum(np.maximum(-floor_xy, floor_xy - 6), 0)
    occlusion = np.exp(-np.linalg.norm(edge_gap, axis=2) / .19)
    floor_light = .92 - .33 * occlusion - .17 * x / WIDTH + .15 * (1 - y / HEIGHT)
    floor_light += .009 * np.sin(2.7 * x + 1.25 * y) * np.sin(3.2 * y - .43 * x)
    floor = linear((105, 115, 113)) * floor_light[..., None]
    for mask, coord, z, gain in (
        (face_x, side_x[..., 1], side_x[..., 2], .81),
        (face_y, side_y[..., 0], side_y[..., 2], .62),
    ):
        inlay = .10 * np.exp(-((z + .073) / .010) ** 2)
        wood = gain + inlay + .034 * np.sin(coord * 15.6 + 3.6 * np.sin(30 * z))
        floor[mask] = linear((155, 132, 99)) * wood[mask, None]

    center = np.array((4.74, 4.09), dtype=np.float32)
    radius, height = 1.04, 2.44
    light = visibility(xy, center, radius, height)
    check = (np.floor(xy).astype(int).sum(axis=2) % 2) == 0
    grain = np.sin(79 * xy[..., 0] + 113 * xy[..., 1]) * np.sin(139 * xy[..., 0] - 45 * xy[..., 1])
    tile_edge = np.min(np.abs(xy - np.round(xy)), axis=2)
    grout = 1 - .20 * np.exp(-(tile_edge / .014) ** 2) + .004 * grain
    # The broad tile interiors are flat. Only the seams get texture.
    grout = np.where(tile_edge > .048, 1, grout)

    hit, top, point = cylinder_hit(origin, eye, center, radius, height)
    cylinder_xy = point[..., :2] - center
    radial = np.linalg.norm(cylinder_xy, axis=2)
    azimuth = np.arctan2(cylinder_xy[..., 1], cylinder_xy[..., 0])
    z = point[..., 2]
    glaze = .018 * np.sin(azimuth * 94 + z * 144) * np.cos(z * 173)
    glaze += .023 * np.cos(azimuth * 14 + 4.8 * np.sin(9.5 * z))
    top_shade = .83 + .13 * cylinder_xy[..., 0] + .08 * cylinder_xy[..., 1]
    top_shade -= .20 * np.exp(-((radial - radius + .056) / .020) ** 2)
    top_shade += .20 * np.exp(-((radial - radius + .015) / .014) ** 2)
    top_shade += .009 * np.sin(cylinder_xy[..., 0] * 186) * np.sin(cylinder_xy[..., 1] * 169)
    diffuse = np.maximum(0, np.cos(azimuth + .19))
    shine = .27 * np.exp(-((azimuth + .84) / .36) ** 2)
    side = .42 + .42 * diffuse + shine + glaze
    side -= .12 * np.exp(-np.maximum(z, 0) / .064)
    side += .16 * np.exp(-((z - height + .028) / .025) ** 2)
    cylinder_shade = np.where(top, top_shade, side)
    warm_cylinder = linear((196, 103, 61))
    cool_cylinder = linear((103, 169, 152))

    frames = {}
    for name, fill, full, cylinder_color in (
        ("shadow", np.full(3, linear(GRAY) / linear(225)), np.ones(3), cool_cylinder),
        ("chroma", np.array((.21, .34, .55)), np.array((1.0, .86, .63)), warm_cylinder),
    ):
        assert np.all(full >= fill)
        dark = linear(GRAY) / full
        pale = linear(GRAY) / fill
        light_rgb = fill + light[board, None] * (full - fill)
        tile_rgb = np.where(check[board, None], pale, dark)
        image = floor.copy()
        image[board] = tile_rgb * light_rgb * grout[board, None]
        image[hit] = cylinder_color * cylinder_shade[hit, None]
        frames[name] = png(image)
    probes = (camera.point((1.5, 4.5, 0)), camera.point((2.5, 2.5, 0)))
    return frames, probes


def rounded_box(x, y, cx, cy, w, h, r):
    a, b = abs(x - cx) - w + r, abs(y - cy) - h + r
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r


def edge_frame():
    x, y = canvas()
    horizon = 321
    floor = np.clip((y - horizon) / (HEIGHT - horizon), 0, 1)
    dust = .016 * np.sin(1.89 * y + 2.47 * x) * np.cos(1.29 * x - 2.18 * y)
    vignette = 1 - .18 * ((x - 495) / 520) ** 2
    wall_rgb = linear((63, 116, 124)) * (1.08 - .32 * y / HEIGHT)[..., None]
    floor_rgb = linear((113, 106, 97)) * (.78 + .39 * floor)[..., None]
    occlusion = .78 * np.exp(-((y - 538 - .04 * (x - 530)) / 21) ** 2 - ((x - 554) / 205) ** 4)
    backdrop = np.where((y >= horizon)[..., None], floor_rgb * (1 - occlusion[..., None]), wall_rgb)
    backdrop *= (vignette + dust)[..., None]

    seam = 325
    top = rounded_box(x, y, 479, 218, 178, 107, 37)
    bottom = rounded_box(x, y, 479, 435, 177, 110, 37)
    # Opposing gradients decay to exactly the same plateau outside the joint.
    near_joint = np.maximum(0, 1 - abs(y - seam) / 80) ** 1.90
    bevel_top = np.maximum(0, 1 + top / 26) ** 2
    bevel_bottom = np.maximum(0, 1 + bottom / 24) ** 2
    top_value = GRAY - 78 * near_joint - 19 * bevel_top
    top_value += 23 * bevel_top * np.clip((228 - y) / 140, 0, 1)
    lower_value = GRAY + 112 * near_joint - 22 * bevel_bottom
    lower_value += 38 * bevel_bottom * np.clip((436 - y) / 111, 0, 1)
    mid_seam = (y >= seam - 1) & (y <= seam + 1)
    lower_value = np.where(mid_seam, lower_value - 9, lower_value)
    for mask, intensity in (((top <= 0) & (y < seam), top_value),
                            ((bottom <= 0) & (y >= seam), lower_value)):
        backdrop[mask] = linear(intensity[mask, None])
    return png(backdrop), ((479, 209), (479, 450))


def save(out):
    out.mkdir(parents=True, exist_ok=True)
    board, board_probes = board_frames()
    edge, edge_probes = edge_frame()
    frames = {
        "shadow": (board["shadow"], board_probes),
        "edge": (edge, edge_probes),
        "chroma": (board["chroma"], board_probes),
    }
    results = {}
    originals = Image.new("RGB", (2 * WIDTH + 16, HEIGHT), (34, 38, 37))
    for name, (image, probes) in frames.items():
        draw_labels(image, probes)
        values = measure(image, probes)
        results[name] = {"sample_size": 2 * PROBE_RADIUS + 1, "centers": probes, "rgb": values}
        image.save(out / f"{name}.png")
        proof_sheet(image, probes).save(out / f"{name}-proof.png")
    originals.paste(frames["shadow"][0], (0, 0))
    originals.paste(frames["edge"][0], (WIDTH + 16, 0))
    originals.save(out / "comparison.png")
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=int), encoding="utf-8")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    save(parser.parse_args().out)
