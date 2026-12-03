"""Render the E02 mesh and its directional shadow into one fixed camera."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments" / name) for name in ("02-shadow-matching", "01-shadow-pilot")]
from voxel_mesh import read_obj, wall_shadow
from evaluate import score
from geometry import largest_hole


SCENE = {
    "wall_y": 155.0,
    "camera_azimuth_deg": -33.0,
    "camera_elevation_deg": 9.0,
    "camera_screen_center": [41.0, 12.0],
    "camera_height": 121.0,
    "wall_lit_rgb": [235, 222, 193],
    "wall_shadow_rgb": [66, 56, 47],
    "metal_rgb": [80, 128, 121],
    "shadow_origin_xz": [-51.0, 48.0],
    "shadow_shape_wh": [1225, 1129],
    "shadow_samples_per_unit": 12,
    "camera_samples_per_axis": 2,
}
EMPTY = np.iinfo(np.int64).max
DEPTH_SCALE = 10**6


def rasterize(vertices, triangles, width, height):
    """Return nearest depth and triangle ID at integer centers in an orthographic view."""
    vertices = vertices[triangles]
    start = vertices[:, 0]
    edge1, edge2 = vertices[:, 1] - start, vertices[:, 2] - start
    determinant = edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]
    left, top = np.maximum(0, np.ceil(vertices[:, :, :2].min(axis=1) - 1e-9)).astype(int).T
    right, bottom = np.minimum([width - 1, height - 1],
                               np.floor(vertices[:, :, :2].max(axis=1) + 1e-9)).astype(int).T
    visible = np.flatnonzero((np.abs(determinant) > 1e-9) & (right >= left) & (bottom >= top))
    stride = len(triangles) + 1
    # Pack depth and ID so the nearest fragment wins even at duplicate array indices.
    nearest = np.full(width * height, EMPTY, dtype=np.int64)
    for first in range(0, len(visible), 384):
        ids = visible[first:first + 384]
        x = left[ids, None, None] + np.arange((right[ids] - left[ids]).max() + 1)[None, None, :]
        y = top[ids, None, None] + np.arange((bottom[ids] - top[ids]).max() + 1)[None, :, None]
        dx, dy = x - start[ids, 0, None, None], y - start[ids, 1, None, None]
        e1, e2 = edge1[ids, :, None, None], edge2[ids, :, None, None]
        u = (dx * e2[:, 1] - dy * e2[:, 0]) / determinant[ids, None, None]
        v = (dy * e1[:, 0] - dx * e1[:, 1]) / determinant[ids, None, None]
        hit = ((x <= right[ids, None, None]) & (y <= bottom[ids, None, None])
               & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9))
        z = start[ids, 2, None, None] + u * e1[:, 2] + v * e2[:, 2]
        packed = np.rint(z[hit] * DEPTH_SCALE).astype(np.int64) * stride
        packed += ids[np.nonzero(hit)[0]]
        np.minimum.at(nearest, (y * width + x)[hit], packed)
    nearest = nearest.reshape(height, width)
    depth = np.where(nearest == EMPTY, np.inf, (nearest // stride) / DEPTH_SCALE)
    return depth, (nearest % stride).astype(np.int32)


class Renderer:
    def __init__(self, config):
        src = ROOT / config["source_dir"]
        self.mesh_path = src / config["mesh"]
        if hashlib.sha256(self.mesh_path.read_bytes()).hexdigest() != config["mesh_sha256"]:
            raise ValueError("E02 mesh does not match render.json")
        if config["world_up"] != "+Z" or config["light_travel_direction"] != [0, 1, 0]:
            raise ValueError("The orthographic light projection uses +Z up and +Y light travel")
        self.vertices, self.faces = read_obj(self.mesh_path)
        self.triangles = np.concatenate((self.faces[:, [0, 1, 2]], self.faces[:, [0, 2, 3]]))
        self.yaw_sign = config["object_yaw_sign"]
        azimuth = np.deg2rad(SCENE["camera_azimuth_deg"])
        elevation = np.deg2rad(SCENE["camera_elevation_deg"])
        self.right = np.array([np.cos(azimuth), -np.sin(azimuth), 0.0])
        self.forward = np.array([np.sin(azimuth)*np.cos(elevation),
                                 np.cos(azimuth)*np.cos(elevation), -np.sin(elevation)])
        self.up = np.cross(self.right, self.forward)
        self.camera_basis = np.stack((self.right, self.up, self.forward), axis=1)

    def rotated(self, angle):
        a = np.deg2rad(self.yaw_sign * angle)
        c, s = np.cos(a), np.sin(a)
        return self.vertices @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    def light_depth(self, vertices, width, height, x0, top_z, scale):
        pixels = np.column_stack(((vertices[:, 0] - x0) * scale,
                                  (top_z - vertices[:, 2]) * scale, vertices[:, 1]))
        depth, _ = rasterize(pixels, self.triangles, width, height)
        return depth

    def canvas(self, size):
        scale = SCENE["camera_samples_per_axis"]
        width, height = (n * scale for n in size)
        pixels_per_unit = height / SCENE["camera_height"]
        center_u, center_v = SCENE["camera_screen_center"]
        u = center_u + (np.arange(width) + 0.5 - width/2) / pixels_per_unit
        v = center_v - (np.arange(height) + 0.5 - height/2) / pixels_per_unit
        first = u[None, :, None] * self.right + v[:, None, None] * self.up
        wall_depth = (SCENE["wall_y"] - first[:, :, 1]) / self.forward[1]
        wall_x = first[:, :, 0] + wall_depth * self.forward[0]
        wall_z = first[:, :, 2] + wall_depth * self.forward[2]
        wall_x0, wall_z0 = SCENE["shadow_origin_xz"]
        shadow_scale = SCENE["shadow_samples_per_unit"]
        sw, sh = SCENE["shadow_shape_wh"]
        col = np.rint((wall_x - wall_x0) * shadow_scale).astype(np.int32)
        row = np.rint((wall_z0 - wall_z) * shadow_scale).astype(np.int32)
        within = (col >= 0) & (col < sw) & (row >= 0) & (row < sh)
        pool = np.exp(-((u[None, :] - 61)/102)**2 - ((v[:, None] - 28)/102)**2)
        paper = (0.84 + 0.16 * pool)[:, :, None] * np.asarray(SCENE["wall_lit_rgb"])
        shade = (0.80 + 0.20 * pool)[:, :, None] * np.asarray(SCENE["wall_shadow_rgb"])
        return dict(size=size, width=width, height=height, ppu=pixels_per_unit, wall_depth=wall_depth,
                    shadow_rows=row[within], shadow_cols=col[within], within=within,
                    paper=paper.astype(np.uint8), shade=shade.astype(np.uint8))

    def render(self, angle, canvas, hide=False, diagnostics=False):
        rgb = canvas["paper"].copy()
        if hide:
            return self.resolve(rgb, canvas)
        vertices = self.rotated(angle)
        light = self.light_depth(vertices, *SCENE["shadow_shape_wh"], *SCENE["shadow_origin_xz"],
                                 SCENE["shadow_samples_per_unit"])
        shadow = np.zeros(rgb.shape[:2], dtype=bool)
        shadow[canvas["within"]] = light[canvas["shadow_rows"], canvas["shadow_cols"]] < SCENE["wall_y"]
        rgb[shadow] = canvas["shade"][shadow]

        camera = vertices @ self.camera_basis
        cu, cv = SCENE["camera_screen_center"]
        camera[:, 0] = (camera[:, 0] - cu) * canvas["ppu"] + canvas["width"]/2 - 0.5
        camera[:, 1] = (cv - camera[:, 1]) * canvas["ppu"] + canvas["height"]/2 - 0.5
        depth, index = rasterize(camera, self.triangles, canvas["width"], canvas["height"])
        body = depth < canvas["wall_depth"]
        faces = vertices[self.triangles]
        normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        base = np.array(SCENE["metal_rgb"])
        direct = np.maximum(0, -normal[:, 1])
        upwards = normal[:, 2] * 0.5 + 0.5
        face_colors = base * (0.53 + 0.46 * direct + 0.28 * upwards)[:, None]
        face_colors += (direct * upwards * 12)[:, None]
        rgb[body] = face_colors[index[body]].clip(0, 255).astype(np.uint8)
        image = self.resolve(rgb, canvas)
        if diagnostics:
            return image, shadow, body, light
        return image

    @staticmethod
    def resolve(rgb, canvas):
        return Image.fromarray(rgb).resize(canvas["size"], Image.Resampling.BOX)


def load(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    out = ROOT / config["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    return config, out, Renderer(config)


def preview(config, out, renderer):
    canvas = renderer.canvas(config["preview_wh"])
    for angle in config["preview_angles_deg"]:
        renderer.render(angle, canvas).save(out / f"preview-{angle:03d}.png")


def verify(config, out, renderer):
    src = renderer.mesh_path.parent
    width, height = config["wall_qa_grid_wh"]
    x0, top_z = -(width // 2), height // 2
    with (src / config["reference_angles"]).open(newline="", encoding="utf-8") as f:
        reference = {float(r["angle"]): r for r in csv.DictReader(f)}
    rows = []
    for subject in ("key", "bird"):
        with Image.open(src / config[f"{subject}_target"]) as image:
            target = np.asarray(image.convert("L")) < 128
        hole = largest_hole(target) if subject == "key" else None
        for angle in config[f"{subject}_qa_angles_deg"]:
            depth = renderer.light_depth(renderer.rotated(angle), width, height, x0, top_z, 1)
            shadow = depth < SCENE["wall_y"]
            result = score(shadow, target, hole)
            old = reference[angle]
            reference_mask = wall_shadow(renderer.vertices, renderer.faces, angle, height, width)
            rows.append(dict(angle=angle, subject=subject, **result, reference_iou=float(old["iou"]),
                             delta_iou=result["iou"] - float(old["iou"]),
                             differing_pixels=int(np.count_nonzero(shadow ^ reference_mask))))
    with (out / "angles.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["angle"] in (0, 90) and (row["differing_pixels"] or
                any(row[k] != int(reference[row["angle"]][k]) for k in ("tp", "fp", "fn"))):
            raise RuntimeError(f"Endpoint shadow mismatch {row}")
    if not rows[0]["hole"]:
        raise RuntimeError("Original bow opening is missing")

    canvas = renderer.canvas(config["preview_wh"])
    blank = renderer.render(0, canvas, hide=True)
    blank.save(out / "control-empty.png")
    wall_checks = []
    for angle in (0, 90):
        frame, shadow, body, light = renderer.render(angle, canvas, diagnostics=True)
        small_shape = np.asarray(frame).shape[:2]
        n = SCENE["camera_samples_per_axis"]
        shadow = shadow.reshape(small_shape[0], n, small_shape[1], n)
        body = body.reshape(small_shape[0], n, small_shape[1], n).any(axis=(1, 3))
        expected = shadow.any(axis=(1, 3)) & ~body
        image = np.asarray(frame)
        measured = (np.asarray(blank)[:, :, 0].astype(int) - image[:, :, 0] > 16) & ~body
        camera_mismatch = int(np.count_nonzero(expected ^ measured))
        xx, zz = np.meshgrid(x0 + np.arange(width), top_z - np.arange(height))
        sx0, sz0 = SCENE["shadow_origin_xz"]
        ss = SCENE["shadow_samples_per_unit"]
        col, row = ((xx - sx0)*ss).astype(int), ((sz0 - zz)*ss).astype(int)
        inside = (col >= 0) & (col < light.shape[1]) & (row >= 0) & (row < light.shape[0])
        actual = np.zeros((height, width), dtype=bool)
        actual[inside] = light[row[inside], col[inside]] < SCENE["wall_y"]
        comparison = wall_shadow(renderer.vertices, renderer.faces, angle, height, width)
        map_mismatch = int(np.count_nonzero(comparison ^ actual))
        overlaps = int(np.count_nonzero(shadow.any(axis=(1, 3)) & body))
        wall_checks.append(dict(angle=angle, visible_shadow_pixels=int(measured.sum()),
                                wall_difference_mismatch=camera_mismatch,
                                beauty_map_qa_grid_mismatch=map_mismatch, overlap_pixels=overlaps))
        frame.save(out / f"control-mesh-{angle:03d}.png")
        if camera_mismatch or map_mismatch or overlaps or not measured.any():
            raise RuntimeError(f"Beauty control check failed {wall_checks[-1]}")
    (out / "verification.json").write_text(json.dumps(wall_checks, indent=2) + "\n", encoding="utf-8")
    print("Verified endpoints, bow opening and empty-scene controls:", wall_checks, flush=True)


def export(config, out, renderer):
    verify(config, out, renderer)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg must be on PATH")
    start = time.perf_counter()
    width, height = config["video_wh"]
    canvas = renderer.canvas((width, height))
    stills = {a: renderer.render(a, canvas) for a in config["preview_angles_deg"]}
    for angle, image in stills.items():
        image.save(out / f"still-{angle:03d}.png")
    board = Image.new("RGB", (960, 204), "#201c19")
    draw = ImageDraw.Draw(board)
    for i, (angle, image) in enumerate(stills.items()):
        board.paste(image.resize((320, 180), Image.Resampling.LANCZOS), (i * 320, 24))
        draw.text((i * 320 + 12, 5), f"{angle}°", fill="#f9efda")
    board.save(out / "comparison.png")
    blind = out / "recognition"
    blind.mkdir(exist_ok=True)
    stills[90].save(blind / "01.png")
    stills[0].save(blind / "02.png")
    with TemporaryDirectory(dir=out) as folder:
        video = Path(folder) / "quarter-turn.mp4"
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate",
                   str(config["fps"]), "-i", "-", "-an", "-c:v", "libx264", "-crf", "17",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        key_end = config["key_hold_last_frame"]
        bird_start = config["bird_hold_first_frame"]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for frame in range(config["frame_count"]):
                    if frame <= key_end:
                        image = stills[0]
                    elif frame >= bird_start:
                        image = stills[90]
                    else:
                        t = (frame - key_end) / (bird_start - key_end)
                        image = renderer.render(90*(3*t*t - 2*t*t*t), canvas)
                    encoder.stdin.write(image.tobytes())
                    if (frame + 1) % 24 == 0:
                        print(f"Encoded input {frame + 1}/{config['frame_count']}", flush=True)
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg rejected the video stream")
        video.replace(out / video.name)
    metadata = dict(config=config, scene=SCENE, renderer="CPU orthographic triangle z-buffer",
                    encoding="libx264 CRF 17 yuv420p faststart", python=sys.version.split()[0],
                    numpy=np.__version__, pillow=Image.__version__,
                    ffmpeg=subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0],
                    render_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    export_seconds=round(time.perf_counter() - start, 2))
    (out / "scene.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preview", "verify", "export"))
    parser.add_argument("--config", type=Path, default=HERE / "render.json")
    args = parser.parse_args()
    config, out, renderer = load(args.config)
    {"preview": preview, "verify": verify, "export": export}[args.action](config, out, renderer)


if __name__ == "__main__":
    main()
