"""Two cast shadows on one ceramic board, with matched target patches."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiments/22-inferred-surface"))
from render import HEIGHT, WIDTH, BoardCamera, canvas, cylinder_hit, font, linear, png, unit


BOARD = (7, 6)
BLOCKER = np.array((3.5, 3.79), dtype=np.float32)
RADIUS, TALL = .82, 2.67
TARGET_POSITIONS = ((1.5, 2.5), (5.5, 2.5))
TARGET_RGB = (111, 109, 113)
AMBIENT = .026
LIGHT_DIRS = ((1.29, .83), (-1.29, .83))


class Camera(BoardCamera):
    def __init__(self):
        self.eye = unit((.095, -.86, 1.14)).astype(np.float32)
        self.right = unit(np.cross((0, 0, 1), self.eye)).astype(np.float32)
        self.up = np.cross(self.eye, self.right)
        self.look = np.array((3.48, 3.06, .38), dtype=np.float32)
        self.scale = 95


def lights():
    target = linear(TARGET_RGB)
    warm = np.array((.77, .46, .169)) + AMBIENT
    cool = np.array((.19, .62, .83)) + AMBIENT
    weights = np.array((.2126, .7152, .0722))
    cool *= ((target / cool) @ weights) / ((target / warm) @ weights)
    return np.stack((warm - AMBIENT, cool - AMBIENT)).astype(np.float32)


def visibility(xy, direction):
    offset = xy - BLOCKER
    opened = np.zeros(xy.shape[:2], dtype=np.float32)
    taps = np.linspace(-.099, .099, 5)
    for i in taps:
        for j in taps:
            d = np.array((direction[0] + i, direction[1] + j), dtype=np.float32)
            closest = np.clip(-np.sum(offset * d, axis=2) / (d @ d), 0, TALL)
            pos = offset + closest[..., None] * d
            signed = np.linalg.norm(pos, axis=2) - RADIUS
            coverage = np.clip((signed + .035) / .07, 0, 1)
            opened += coverage * coverage * (3 - 2 * coverage)
    return opened / len(taps) ** 2


def texture_photo(path):
    source = linear(np.asarray(Image.open(path).convert("RGB")))
    y = source @ np.array((.2126, .7152, .0722))
    smooth = gaussian_filter(y, 15)
    details = (y - smooth) / np.maximum(smooth, .03)
    return np.clip(details * 1.8, -.13, .13).astype(np.float32)


def sample_texture(texture, u, v):
    h, w = texture.shape
    index_u = (w - 2) * (.13 + .74 * (u % 1)) + 1
    index_v = (h - 2) * (.13 + .74 * (v % 1)) + 1
    return map_coordinates(texture, (index_v, index_u), order=1, mode="nearest")


def board_reflectance(x, y, texture, samples):
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - ix, y - iy
    palette = linear(((224, 217, 200), (128, 141, 139),
                      (174, 128, 103), (151, 155, 179), (145, 156, 105)))
    mix = np.where((ix + iy) % 2 == 0, 0, 1)
    mix = np.where((mix == 1) & (iy % 3 == 0), 2, mix)
    mix = np.where((mix == 1) & (iy % 3 == 1), 3, mix)
    mix = np.where((mix == 1) & (iy % 3 == 2), 4, mix)
    result = palette[mix]
    seam = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    tile_edge = .68 + .32 * np.clip(seam / .028, 0, 1)
    detail = sample_texture(texture, x + .17 * iy, y + .33 * ix)
    tone = tile_edge * (1 + detail * .61)
    for tile, (cx, cy) in enumerate(TARGET_POSITIONS):
        inside = (ix == int(cx)) & (iy == int(cy))
        result[inside] = samples[tile]
        zone = np.maximum(abs(u - .5), abs(v - .5))
        fade = np.clip((zone - .26) / .12, 0, 1)
        tone[inside] = tile_edge[inside] * (1 + detail[inside] * .56 * fade[inside])
    return result * tone[..., None]


def base_plane(ray, eye, plane_t, board, texture):
    width, depth = BOARD
    side_floor = ray - (plane_t + .24 / eye[2])[..., None] * eye
    floor_dist = np.maximum(np.maximum(-side_floor[..., :2], side_floor[..., :2] - BOARD), 0)
    contact = np.exp(-np.linalg.norm(floor_dist, axis=2) / .16)
    grain = sample_texture(texture, side_floor[..., 0] / 4.3, side_floor[..., 1] / 4.6)
    desk = linear((93, 94, 89)) * ((.84 - .41 * contact + grain * .49)[..., None])

    tx = (ray[..., 0] - width) / eye[0]
    ty = ray[..., 1] / eye[1]
    front = ray - ty[..., None] * eye
    right = ray - tx[..., None] * eye
    face_x = ~board & (right[..., 1] >= 0) & (right[..., 1] <= depth)
    face_y = ~board & (front[..., 0] >= 0) & (front[..., 0] <= width)
    face_x &= (right[..., 2] < 0) & (right[..., 2] >= -.24)
    face_y &= (front[..., 2] < 0) & (front[..., 2] >= -.24)
    for face, coord, z, strength in (
        (face_y, front[..., 0], front[..., 2], .69),
        (face_x, right[..., 1], right[..., 2], .80),
    ):
        burnish = .13 * np.exp(-((z + .055) / .012) ** 2)
        wood = strength + burnish + .040 * np.sin(21 * coord + 4 * np.sin(25 * z))
        desk[face] = linear((142, 121, 95)) * wood[face, None]
    return desk


def cylinder(ray, eye, texture):
    hit, top, point = cylinder_hit(ray, eye, BLOCKER, RADIUS, TALL)
    p = point[..., :2] - BLOCKER
    angle = np.arctan2(p[..., 1], p[..., 0])
    normal = np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=2)
    normal[top] = (0, 0, 1)
    side_texture = sample_texture(texture, angle / (2 * np.pi), point[..., 2] / TALL)
    cap_texture = sample_texture(texture, p[..., 0] / 1.85 + .5, p[..., 1] / 1.85 + .5)
    fine = np.where(top, cap_texture, side_texture)
    edge = np.where(top, np.linalg.norm(p, axis=2) - RADIUS, point[..., 2] - TALL)
    trim = .057 * np.exp(-((edge + .062) / .021) ** 2)
    pigment = linear((206, 200, 184)) * (1 + fine[..., None] * .84 - trim[..., None])
    return hit, normal, pigment


def scene(texture):
    x, y = canvas()
    camera = Camera()
    ray = camera.ray_origins(x, y)
    eye = camera.eye
    plane_t = ray[..., 2] / eye[2]
    xy = ray[..., :2] - plane_t[..., None] * eye[:2]
    u, v = xy.transpose(2, 0, 1)
    board = np.all((xy >= 0) & (xy < np.asarray(BOARD)), axis=2)

    gains = lights()
    lit_by = np.stack([visibility(xy, direction) for direction in LIGHT_DIRS], axis=2)
    material = linear(TARGET_RGB) / (gains[::-1] + AMBIENT)
    assert np.all(material <= 1)
    reflectance = board_reflectance(u, v, texture, material)
    hit, normals, caster = cylinder(ray, eye, texture)
    illumination = []
    for direction in LIGHT_DIRS:
        light_vector = unit((*direction, 1))
        illumination.append(np.maximum(normals @ light_vector, 0) / light_vector[2])
    plane = base_plane(ray, eye, plane_t, board, texture)
    probes = [camera.point((xx, yy, 0)) for xx, yy in TARGET_POSITIONS]
    frames = {}
    for name, active in (("crossed", (1, 1)), ("amber-only", (1, 0)), ("cyan-only", (0, 1)), ("neutral", (0, 0))):
        strength = gains * np.array(active)[:, None]
        desk = plane.copy()
        if name == "neutral":
            desk[board] = reflectance[board] * .88
            desk[hit] = caster[hit] * (.52 + .38 * (normals[hit] @ unit((.25, -.72, 1))).clip(0, 1))[:, None]
        else:
            desk[board] = reflectance[board] * (AMBIENT + lit_by[board] @ strength)
            direct = np.column_stack([l[hit] for l in illumination])
            desk[hit] = caster[hit] * (.11 + direct @ strength)
        frames[name] = png(desk)

    hits = []
    for x0, y0 in probes:
        footprint = lit_by[2*(y0-12):2*(y0+13), 2*(x0-12):2*(x0+13)]
        hits.append((footprint.min(axis=(0, 1)).tolist(), footprint.max(axis=(0, 1)).tolist()))
    assert hits == [([0.0, 1.0], [0.0, 1.0]), ([1.0, 0.0], [1.0, 0.0])]
    return frames, probes, material, hits


def save(out):
    frames, probes, materials, hits = scene(texture_photo(out / "sdxl-ceramic.png"))
    image = np.asarray(frames["crossed"])
    proof = Image.new("RGB", (WIDTH, HEIGHT), (105, 106, 103))
    for (x, y), letter in zip(probes, "AB"):
        crop = frames["crossed"].crop((x - 12, y - 12, x + 13, y + 13))
        assert np.all(np.asarray(crop) == TARGET_RGB), (x, y, image[y, x])
        proof.paste(crop.resize((75, 75), Image.Resampling.NEAREST), (x - 37, y - 37))
        ImageDraw.Draw(proof).text((x, y-51), letter, font=font(16), fill="#eeeeea", anchor="mm")
    proof.save(out / "patches-only.png")
    for name, frame in frames.items():
        draw = ImageDraw.Draw(frame)
        for (x, y), letter in zip(probes, "AB"):
            if name in {"crossed", "neutral"}:
                draw.text((x, y-26), letter, font=font(15), fill="#e6e2d7", anchor="mm", stroke_width=1,
                          stroke_fill="#393835")
        frame.save(out / f"{name}.png")
    compare = Image.new("RGB", (WIDTH + 12, HEIGHT // 2), (34, 36, 35))
    for i, mode in enumerate(("amber-only", "cyan-only")):
        compare.paste(frames[mode].resize((WIDTH//2, HEIGHT//2), Image.Resampling.LANCZOS), (i * (WIDTH//2+12), 0))
    compare.save(out / "one-light-at-a-time.png")
    luminance = materials @ np.array((.2126, .7152, .0722))
    report = {
        "shadow_visibilities_min_max": hits,
        "light_order": ["amber", "cyan"],
        "sample_centers": probes,
        "equal_pixels_in_each_patch": 625,
        "sample_srgb": TARGET_RGB,
        "neutral_material_Lstar": np.round(116 * np.cbrt(luminance) - 16, 3).tolist(),
        "direction_xy_per_z": LIGHT_DIRS,
        "light_gains": lights().astype(float).round(5).tolist(),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    save(parser.parse_args().out)
