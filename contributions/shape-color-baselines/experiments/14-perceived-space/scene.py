"""Measure, export, and render rooms sampled by the 3-D diffusion model."""

import argparse
import heapq
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
import torch
import torch.nn.functional as F

from volume import CELL, LABELS, ORIGIN, SHAPE, TRUNCATION


def inspect(field):
    # Minimum free-space clearance from knee through eye height, in the raw sample.
    walkable = np.min(field[:, 4:10, :], axis=1) > 0
    components, _ = ndimage.label(walkable)
    root = components[0, SHAPE[2] // 2]
    connected = walkable & (components == root) if root else np.zeros_like(walkable)
    depth, lateral = np.where(connected)
    stats = {
        "connected_cells": int(connected.sum()),
        "other_cells": int(walkable.sum() - connected.sum()),
        "max_depth_m": round(float((depth.max() + 0.5) * CELL), 3) if len(depth) else None,
        "left_edge_m": round(float(ORIGIN[0] + (lateral.min() + 0.5) * CELL), 3) if len(depth) else None,
        "right_edge_m": round(float(ORIGIN[0] + (lateral.max() + 0.5) * CELL), 3) if len(depth) else None,
    }
    return connected, stats


def route(connected, aim):
    # Dijkstra through the sampled free-space mask, with a preference for clearance.
    clearance = ndimage.distance_transform_edt(np.pad(connected, 1))[1:-1, 1:-1]
    start = (0, SHAPE[2] // 2)
    frontier = [(0., start)]
    costs = {start: 0.}
    origins = {}
    while frontier:
        cost, location = heapq.heappop(frontier)
        if cost > costs[location]:
            continue
        row, col = location
        for dz, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            next_pos = row + dz, col + dx
            z, x = next_pos
            if not (0 <= z < connected.shape[0] and 0 <= x < connected.shape[1] and connected[next_pos]):
                continue
            new = cost + 1 + 5 / clearance[next_pos] ** 2
            if new < costs.get(next_pos, math.inf):
                origins[next_pos] = location
                costs[next_pos] = new
                heapq.heappush(frontier, (new, next_pos))
    side = {"left": -1, "right": 1}.get(aim, 0)

    def score(node):
        z, x = node
        if side:
            reach = side * (x - start[1]) * 2.2 + z * 0.31
        else:
            reach = z - abs(x - start[1]) * 0.30
        return reach + 2.4 * clearance[node]

    finish = max(costs, key=lambda node: (clearance[node] >= 2, score(node)))
    trail = [finish]
    while trail[-1] != start:
        trail.append(origins[trail[-1]])
    trail = np.array(trail[::-1], dtype=np.float64)
    world = np.stack((ORIGIN[0] + (trail[:, 1] + 0.5) * CELL,
                      (trail[:, 0] + 0.5) * CELL), axis=1)
    world = np.vstack(([0., -3.15], [0., -0.24], world))
    if len(world) > 4:
        world[2:-1] = 0.20 * world[1:-2] + 0.60 * world[2:-1] + 0.20 * world[3:]
    return world


def figure(out, fields, paths, seed):
    fontfile = "C:/Windows/Fonts/malgun.ttf"
    heading = ImageFont.truetype(fontfile, 35)
    title = ImageFont.truetype(fontfile, 23)
    small = ImageFont.truetype(fontfile, 16)
    full = Image.new("RGB", (1130, 750), "#171914")
    d = ImageDraw.Draw(full)
    d.text((45, 22), "믿는 방향", fill="#f1edda", font=heading)
    d.text((45, 80), "같은 입구에서 확산 모델이 생성한 통과 가능 영역", fill="#c0bead", font=small)
    s, top, left = 16, 149, 46
    for i, (name, title_text) in enumerate((("recess", "얕은 벽감"), ("left", "왼쪽으로 꺾이는 통로"))):
        air, stat = inspect(fields[name])
        start_x = left + i * 536
        d.text((start_x, top - 34), title_text, fill="#f1edda", font=title)
        for z in range(32):
            for x in range(32):
                fill = "#c0a673" if air[z, x] else ("#33372c" if (z // 4 + x // 4) % 2 else "#2e3228")
                px, py = start_x + s * x, top + s * (31 - z)
                d.rectangle((px, py, px + s - 1, py + s - 1), fill=fill)
        visible = paths[name][paths[name][:, 1] > 0]
        samples = [(start_x + (wx - ORIGIN[0]) / CELL * s, top + (32 - wz / CELL) * s)
                   for wx, wz in visible]
        if len(samples) > 1:
            d.line(samples, fill="#572d24", width=3)
        if samples:
            x, y = samples[-1]
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#572d24")
        entry_x = start_x + 16 * s
        d.line((entry_x, top + 32 * s + 3, entry_x, top + 32 * s + 16), fill="#e7d8aa", width=2)
        d.text((start_x, top + 32 * s + 31), f"입구에서 닿는 최대 깊이 {stat['max_depth_m']:.2f} m", fill="#e7d8aa", font=small)
    full.save(out / "floorplans.png")


class Renderer:
    def __init__(self, field, width, height, aperture):
        self.device = "cuda"
        self.field = torch.as_tensor(field, device=self.device)[None, None]
        self.origin = self.tensor(ORIGIN)
        self.extents = self.tensor((SHAPE[2] * CELL, SHAPE[1] * CELL, SHAPE[0] * CELL))
        self.aperture = aperture
        self.width, self.height = width, height
        py, px = torch.meshgrid(torch.arange(height, device=self.device) + 0.5,
                                torch.arange(width, device=self.device) + 0.5, indexing="ij")
        self.px = (2 * px / width - 1) * (width / height) * 0.56
        self.py = (1 - 2 * py / height) * 0.56

    def tensor(self, array):
        return torch.tensor(array, dtype=torch.float32, device=self.device)

    def distance(self, point):
        x, y, z = point.unbind(dim=-1)
        # This shared exterior and aperture are the observed constraint, not the generated interior.
        outside = torch.minimum(torch.minimum(3.2 - x.abs(), torch.minimum(y, 3.25 - y)),
                                torch.minimum(-z, z + 7))
        center, width, height = self.aperture
        jamb = torch.minimum(torch.minimum(width / 2 - (x - center).abs(), torch.minimum(y, height - y)),
                             torch.minimum(z + 0.36, 0.54 - z))
        u = (point - self.origin) / self.extents
        distance = F.grid_sample(self.field, (u * 2 - 1).view(1, self.height, self.width, 1, 3),
                                 padding_mode="border", align_corners=False)[0, 0, :, :, 0]
        inner = torch.minimum(distance * TRUNCATION, z - 0.28)
        inner = torch.minimum(inner, ((0.5 - (u - 0.5).abs()) * self.extents).amin(dim=-1))
        return torch.maximum(torch.maximum(outside, jamb), inner)

    @torch.inference_mode()
    def frame(self, eye, direction):
        eye = self.tensor(eye)
        forward = F.normalize(self.tensor(direction), dim=0)
        right = F.normalize(torch.linalg.cross(self.tensor([0., 1., 0.]), forward), dim=0)
        up = torch.linalg.cross(forward, right)
        ray = F.normalize(forward + self.px[..., None] * right + self.py[..., None] * up, dim=-1)
        depth = torch.zeros_like(self.px)
        for _ in range(105):
            point = eye + ray * depth[..., None]
            ds = self.distance(point)
            depth = depth + torch.where(ds > 0.006, ds * 0.82, 0)
        point = eye + ray * depth[..., None]
        ds = self.distance(point)
        g = []
        for direction in ((.016, 0, 0), (0, .016, 0), (0, 0, .016)):
            delta = self.tensor(direction)
            g.append(self.distance(point + delta) - self.distance(point - delta))
        normal = F.normalize(torch.stack(g, dim=-1), dim=-1)
        x, y, z = point.unbind(dim=-1)
        coarse = torch.sin(3.4*x + 2.1*y - 9.6*z) * torch.sin(7.3*x - 4.7*y + 8.3*z)
        fine = torch.sin(44.0*x + 12.6*y + 31.0*z) * torch.sin(20.1*x - 26.0*y + 17.8*z)
        grit = torch.frac(torch.sin(x * 291.0 + y * 361.9 + z * 193.2) * 1024.716) * 0.010
        exterior = self.tensor([0.70, 0.65, 0.53])
        interior = self.tensor([0.56, 0.54, 0.45])
        wall = torch.lerp(exterior, interior, (z * 4).clamp(0, 1)[..., None])
        wall += (coarse * 0.023 + fine * 0.009 + grit)[..., None]
        floor = self.tensor([0.34, 0.33, 0.28]) + (coarse * 0.019 + fine * 0.007 + grit)[..., None]
        material = torch.lerp(wall, floor, (normal[..., 1].clamp(0, 1) ** 8)[..., None])
        seam_dist = torch.minimum((y - 2.67).abs(), (x.abs() - 1.26).abs())
        seam = torch.exp(-seam_dist * 290) * ((z.abs() < 0.025) & (normal[..., 2] < -0.7))
        material *= (1 - 0.21 * seam)[..., None]
        light = self.tensor([-1.20, 2.89, -2.56])
        to_light = light - point
        lambert = (F.normalize(to_light, dim=-1) * normal).sum(dim=-1).clamp(0, 1)
        distance2 = to_light.square().sum(-1)
        gallery = 0.43 + 0.52 * lambert / (1 + distance2 * 0.115)
        gallery *= (1 - 0.22 * torch.exp(-7.8 * y.clamp_min(0)))
        beam = ((ray * forward).sum(-1).clamp(0, 1) ** 3.6)
        angle = (-ray * normal).sum(-1).clamp(0, 1)
        reveal = ((eye[2] + 1.45) / 1.65).clamp(0, 1)
        wall_bounce = (normal @ self.tensor([-0.42, 0.55, -0.39])).clamp_min(0)
        lamp = 0.25 + 0.38 * wall_bounce + 0.72 * beam * angle / (1 + 0.37 * depth.square())
        inner = 0.001 + reveal * lamp
        lighting = torch.lerp(gallery, inner, (z / 0.16).clamp(0, 1))
        # An unlit interior is black from the entrance, without swapping the scene.
        lighting = torch.where((z >= 0.034) & (reveal <= 0), 0.0008, lighting)
        strip = torch.exp(-((y - .105) / .012)**2) * (1 - normal[..., 1].abs())
        detail = (strip * reveal * (z > 0.38) * 0.44)[..., None] * self.tensor([1., 0.78, 0.49])
        rgb = (material * lighting[..., None] + detail).clamp(0, 1) ** 0.85
        rgb = torch.where((ds < 0.045)[..., None], rgb, 0.)
        return (rgb * 255 + 0.5).to(torch.uint8).cpu().numpy()


def camera(path, progress, name):
    length = np.cumsum(np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1)])
    smooth = PchipInterpolator(length, path, axis=0)
    end_clearance = 1.84 if name == "left" else 0.27
    shared_walk = 3.44
    if progress <= 0.50:
        here = progress * 2 * shared_walk
    else:
        here = shared_walk + (2 * progress - 1) * (length[-1] - end_clearance - shared_walk)
    pos = smooth(here)
    target = smooth(min(here + 0.90, length[-1]))
    if np.linalg.norm(target - pos) < 0.16:
        target = pos + 0.32 * smooth.derivative()(max(0., here - 0.26))
    delta = target - pos
    delta = delta / max(np.linalg.norm(delta), 0.001)
    tilt = 0.115 + 0.21 * max(0., 2 * progress - 1)
    return (float(pos[0]), 1.43, float(pos[1])), (float(delta[0]), -tilt, float(delta[1]))


def render(out, fields, paths, aperture):
    width, height = 560, 352
    names = ("recess", "left")
    still = {}
    renderer = {name: Renderer(fields[name], width, height, aperture) for name in names}
    for name in names:
        for step in (0., 0.57, 1.):
            still[name, step] = renderer[name].frame(*camera(paths[name], step, name))
    same_start = int(np.abs(still["recess", 0.].astype(int) - still["left", 0.]).max())
    print("Opening frame max RGB difference:", same_start, flush=True)
    for (name, step), frame in still.items():
        Image.fromarray(frame).save(out / f"{name}-{round(step * 100):03d}.png")

    header = Image.new("RGB", (width * 2, 51), "#161813")
    labels = ImageDraw.Draw(header)
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 19)
    labels.text((24, 10), "얕은 벽감", font=font, fill="#f1edda")
    labels.text((width + 24, 10), "왼쪽으로 꺾이는 통로", font=font, fill="#f1edda")
    base = np.asarray(header)[:50]
    frame_height = height + len(base)
    video = out / "perceived-space.mp4"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width * 2}x{frame_height}", "-r", "24", "-i", "-", "-an", "-vcodec", "libx264",
               "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    for i in range(180):
        t = float(np.clip((i - 29) / 121, 0., 1.))
        t = t * t * (3. - 2. * t)
        pair = [still[name, t] if t in (0., 1.) else renderer[name].frame(*camera(paths[name], t, name))
                for name in names]
        frame = np.concatenate((base, np.concatenate(pair, axis=1)), axis=0)
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("Video encoding failed")
    return same_start


def main(out, seed, video):
    sampling = json.loads((out / "sampling.json").read_text(encoding="utf8"))
    fields = {name: np.load(out / f"{name}-{seed}.npy") for name in LABELS}
    comparisons = {}
    for sample_seed in sampling["seeds"]:
        comparisons[sample_seed] = {name: inspect(np.load(out / f"{name}-{sample_seed}.npy"))[1]
                                    for name in LABELS}
    paths = {name: route(inspect(field)[0], name) for name, field in fields.items()}
    figure(out, fields, paths, seed)
    data = dict(seed=seed, results=comparisons, paths={name: path.tolist() for name, path in paths.items()})
    if video:
        data["opening_frame_max_rgb_difference_8bit"] = render(out, fields, paths, sampling["aperture"])
    (out / "verification.json").write_text(json.dumps(data, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=260)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    main(args.out, args.seed, args.video)
