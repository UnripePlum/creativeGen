"""Ray-traced prototype of a photograph with a second view in a cylindrical mirror."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import torch
import torch.nn.functional as F

WIDTH, HEIGHT = 1120, 672
TEX_WIDTH, TEX_HEIGHT = 1008, 720
PAPER = (-2.80, 2.80, -2.70, 1.60)
CAMERA = np.array([0.70, -5.60, 4.50], dtype=np.float32)
LOOK_AT = np.array([0.08, -0.66, 0.18], dtype=np.float32)
CENTER = np.array([0.70, 0.25], dtype=np.float32)
RADIUS, MIRROR_HEIGHT = 0.70, 1.05
FOCAL = 875
ROOM_SHIFT = 0.075


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)


FORWARD = normalize(LOOK_AT - CAMERA)
RIGHT = normalize(np.cross(FORWARD, [0, 0, 1])).astype(np.float32)
UP = np.cross(RIGHT, FORWARD)


def camera_rays(width=WIDTH, height=HEIGHT):
    y, x = np.mgrid[:height, :width].astype(np.float32)
    scale = WIDTH / width
    return normalize(
        FORWARD + (((x + 0.5) * scale - WIDTH / 2) / FOCAL)[..., None] * RIGHT
        + ((HEIGHT / 2 - (y + 0.5) * scale) / FOCAL)[..., None] * UP
    )


def paper_uv(points):
    left, right, near, far = PAPER
    return np.stack(((points[..., 0] - left) / (right - left),
                     (far - points[..., 1]) / (far - near)), axis=-1)


def inside(uv):
    return ((uv >= 0) & (uv <= 1)).all(axis=-1)


def cylinder_hits(rays, lift=0):
    offset = CAMERA[:2] - CENTER
    a = np.sum(rays[..., :2] ** 2, axis=-1)
    b = rays[..., :2] @ offset
    c = offset @ offset - RADIUS ** 2
    discriminant = b ** 2 - a * c
    t = (-b - np.sqrt(discriminant.clip(0))) / a
    points = CAMERA + t[..., None] * rays
    height = points[..., 2]
    side = (discriminant >= 0) & (t > 0) & (height >= lift) & (height <= lift + MIRROR_HEIGHT)
    normal = np.zeros_like(points)
    normal[..., :2] = (points[..., :2] - CENTER) / RADIUS
    bounce = rays - 2 * np.sum(rays * normal, axis=-1)[..., None] * normal
    distance = -height / bounce[..., 2]
    uv = paper_uv(points + distance[..., None] * bounce)
    return side, uv, points, normal, bounce


def sample(image, uv):
    h, w = image.shape[:2]
    coords = (uv[..., 1] * (h - 1), uv[..., 0] * (w - 1))
    return np.stack([map_coordinates(channel, coords, order=1, mode="nearest")
                     for channel in image.transpose(2, 0, 1)], axis=-1)


def load_image(path, size=None):
    im = Image.open(path).convert("RGB")
    if size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255


def save_image(path, data):
    Image.fromarray(np.rint(data.clip(0, 1) * 255).astype(np.uint8)).save(path)


def bbox(mask):
    y, x = np.nonzero(mask)
    return int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)


def pixel_to_sea(u, v, sea, crop_top, crop_bottom):
    return sample(sea, np.stack((0.10 + 0.80 * u.clip(0, 1),
                                crop_top + v.clip(0, 1) * (crop_bottom - crop_top)), axis=-1))


def to_sea_coordinates(x, y, height, box):
    left, top, right, bottom = box
    u = (x - left) / (right - left)
    screen_v = (y - top) / (bottom - top)
    cylinder_v = 1 - height / MIRROR_HEIGHT
    return u, 0.56 * screen_v + 0.44 * cylinder_v


def sea_target(sea, side, points, box, crop_top, crop_bottom):
    y, x = np.mgrid[:side.shape[0], :side.shape[1]].astype(np.float32)
    u, v = to_sea_coordinates(x, y, points[..., 2], box)
    return pixel_to_sea(u, v, sea, crop_top, crop_bottom)


def dense_footprint(box):
    """Find the specular point for each printable texel, including between camera rays."""
    v, u = np.mgrid[0:1:complex(TEX_HEIGHT), 0:1:complex(TEX_WIDTH)].astype(np.float32)
    left, right, near, far = PAPER
    paper = np.stack((left + u * (right - left), far - v * (far - near)), axis=-1)
    eye = CAMERA[:2] - CENTER
    surface = paper - CENTER
    along = normalize(eye)
    across = np.array([-along[1], along[0]], dtype=np.float32)
    angle = np.arctan2(surface @ across, surface @ along)
    low = np.minimum(angle, 0)
    high = np.maximum(angle, 0)
    for _ in range(21):
        mid = (low + high) * 0.5
        normal = np.cos(mid)[..., None] * along + np.sin(mid)[..., None] * across
        tangent = -np.sin(mid)[..., None] * along + np.cos(mid)[..., None] * across
        point = RADIUS * normal
        direction = normalize(eye - point) + normalize(surface - point)
        move_high = (direction * tangent).sum(axis=-1) < 0
        high = np.where(move_high, mid, high)
        low = np.where(move_high, low, mid)
    to_eye = eye - point
    to_paper = surface - point
    eye_dist = np.linalg.norm(to_eye, axis=-1)
    paper_dist = np.linalg.norm(to_paper, axis=-1)
    height = CAMERA[2] * paper_dist / (eye_dist + paper_dist)
    ray = np.concatenate((point + CENTER, height[..., None]), axis=-1) - CAMERA
    depth = ray @ FORWARD
    x = WIDTH / 2 + FOCAL * (ray @ RIGHT) / depth - 0.5
    y = HEIGHT / 2 - FOCAL * (ray @ UP) / depth - 0.5
    su, sv = to_sea_coordinates(x, y, height, box)
    grazing = np.minimum((normalize(to_eye) * normal).sum(axis=-1),
                         (normalize(to_paper) * normal).sum(axis=-1))
    return su, sv, height, grazing


def soft_edge(distance, extent):
    a = np.clip(distance / extent, 0, 1)
    return a * a * (3 - 2 * a)


def palette(sea):
    neutral = sea @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    sea = 0.74 * sea + 0.26 * neutral[..., None]
    return (sea - 0.46) * 0.82 + 0.46


def shifted_room(path):
    original = load_image(path, (TEX_WIDTH, TEX_HEIGHT))
    y, x = np.mgrid[0:1:complex(TEX_HEIGHT), 0:1:complex(TEX_WIDTH)].astype(np.float32)
    y = y + ROOM_SHIFT * (1 - y)
    return sample(original, np.stack((x, y), axis=-1))


def optimize(room, encoded, mix, reflected, uv, mask, sea_strength):
    """Fit one printable RGB texture to both photographs through fixed ray samples."""
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def rgb(array):
        return torch.as_tensor(array, device=device).permute(2, 0, 1)[None]

    room = rgb(room)
    encoded = rgb(encoded)
    mix = torch.as_tensor(mix, device=device)[None, None]
    n = int(mask.sum())
    grid = torch.as_tensor(uv[mask].copy() * 2 - 1, device=device).view(1, 1, n, 2)
    target = torch.as_tensor(reflected[mask].T.copy(), device=device).view(1, 3, 1, n)
    prior = torch.lerp(room, encoded, mix * sea_strength)
    tex = prior.clone().requires_grad_(True)
    solver = torch.optim.Adam([tex], lr=0.010)
    for iteration in range(86):
        solver.zero_grad(set_to_none=True)
        simulated = F.grid_sample(tex, grid, align_corners=True)
        flat_error = ((tex - prior)**2).mean()
        mirror_error = ((simulated - target)**2).mean()
        correction = tex - prior
        smooth = ((correction[..., 1:] - correction[..., :-1])**2).mean()
        smooth = smooth + ((correction[..., 1:, :] - correction[..., :-1, :])**2).mean()
        loss = 5.0 * flat_error + (0.11 * sea_strength) * mirror_error + 11.0 * smooth
        loss.backward()
        solver.step()
        with torch.no_grad():
            tex.clamp_(0.015, 0.985)
        if iteration in (43, 68):
            solver.param_groups[0]["lr"] *= 0.42
    return tex.detach()[0].permute(1, 2, 0).cpu().numpy()


def floor_color(position, uv, texture, rng, lift):
    x, y = position[..., 0], position[..., 1]
    grain = rng.normal(0, 0.003, size=x.shape).astype(np.float32)
    wash = 0.93 + 0.07 * np.cos((x + 1) / 2.75) - 0.052 * (y + 0.4) / 3
    desk = wash[..., None] * np.array([0.158, 0.151, 0.143], dtype=np.float32)
    desk = desk + (grain + 0.003 * np.sin(32 * x + 2 * np.sin(6 * y)))[..., None]
    # The lit room receives and reflects light on a single matte print.
    paper = 0.94 * sample(texture, uv) + 0.018
    border = inside(uv) & (
        (uv[..., 0] <= 0.010) | (uv[..., 0] >= 0.990)
        | (uv[..., 1] <= 0.015) | (uv[..., 1] >= 0.985)
    )
    paper[border] = [0.88, 0.864, 0.828]
    lit = np.where(inside(uv)[..., None], paper, desk)
    if lift is not None:
        contact = np.linalg.norm(position[..., :2] - CENTER, axis=-1) - RADIUS
        shift = np.stack((x - CENTER[0] - 0.20 - 0.51 * lift,
                          y - CENTER[1] - 0.25 - 0.42 * lift), axis=-1)
        cast = np.linalg.norm(shift, axis=-1) - RADIUS
        dim = 1 - 0.16 * np.exp(-np.maximum(cast, 0)**2 / (0.20 + lift * 0.20)**2)
        dim -= 0.27 * np.exp(-np.maximum(contact, 0)**2 / 0.100**2 - 5 * lift)
        lit *= dim[..., None]
    return lit


def render(texture, rays, lift=None):
    plane = CAMERA + (-CAMERA[2] / rays[..., 2])[..., None] * rays
    flat = floor_color(plane, paper_uv(plane), texture, np.random.default_rng(4), lift)
    if lift is None:
        return flat
    side, uv, points, normals, bounce = cylinder_hits(rays, lift)
    reflected = sample(texture, uv)
    reflected = np.where(inside(uv)[..., None], reflected, np.array([0.19, 0.181, 0.166]))
    reflected = reflected * np.array([0.81, 0.86, 0.90]) + np.array([0.040, 0.048, 0.055])
    # Dim specularity at either edge and a thin metal rim indicate the material.
    cosine = (-normals * rays).sum(axis=-1).clip(0, 1)
    edge = (1 - cosine)**6
    stripe = np.exp(-((normals[..., 0] + 0.35) / 0.22)**2)
    reflected = reflected * (1 - 0.14 * edge[..., None])
    reflected += (0.054 * stripe + 0.055 * edge)[..., None]
    strips = np.minimum(points[..., 2] - lift, lift + MIRROR_HEIGHT - points[..., 2])
    reflected = np.where((strips < 0.012)[..., None],
                         np.array([0.32, 0.34, 0.35]) * (0.84 + 0.34 * cosine[..., None]),
                         reflected)
    flat[side] = reflected[side]
    cap_z = lift + MIRROR_HEIGHT
    cap = CAMERA + ((cap_z - CAMERA[2]) / rays[..., 2])[..., None] * rays
    radius = np.linalg.norm(cap[..., :2] - CENTER, axis=-1)
    top = (radius <= RADIUS) & (cap_z < CAMERA[2])
    cap_glow = 0.54 + 0.17 * np.exp(-((cap[..., 0] - CENTER[0] + 0.36) / 0.52)**2)
    cap_glow += 0.011 * np.sin(161 * radius)
    cap_glow = np.where(radius > RADIUS - 0.019, 0.32 + 0.55 * cap_glow, cap_glow)
    flat[top] = cap_glow[top, None] * np.array([0.94, 0.965, 0.975])
    return flat


def video(out, tex):
    rays = camera_rays(960, 576)
    stages = 144
    video_path = out / "windowless-room.mp4"
    argv = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "960x576", "-r", "24", "-i", "-", "-an", "-c:v", "libx264", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video_path)]
    process = subprocess.Popen(argv, stdin=subprocess.PIPE)
    for index in range(stages):
        t = np.clip((index - 30) / 49, 0, 1)
        eased = t * t * (3 - 2 * t)
        lift = 3.94 * (1 - eased)
        frame = render(tex, rays, None if index <= 30 else lift)
        process.stdin.write(np.rint(frame.clip(0, 1) * 255).astype(np.uint8).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg could not write the prototype")


def main(out, target_dir, room_seed, sea_seed, crop_top, crop_bottom, reworked):
    out.mkdir(parents=True, exist_ok=True)
    room_source = target_dir / f"room-{room_seed}.png"
    direct = load_image(room_source, (TEX_WIDTH, TEX_HEIGHT)) if reworked else shifted_room(room_source)
    sea = load_image(target_dir / f"sea-{sea_seed}.png")
    rays = camera_rays()
    side, uv, points, normals, bounce = cylinder_hits(rays)
    box = bbox(side)
    sea_reference = palette(sea_target(sea, side, points, box, crop_top, crop_bottom))
    valid = side & inside(uv)
    su, sv, height, grazing = dense_footprint(box)
    encoded = palette(pixel_to_sea(su, sv, sea, crop_top, crop_bottom))
    v, u = np.mgrid[0:1:complex(TEX_HEIGHT), 0:1:complex(TEX_WIDTH)].astype(np.float32)
    bounded = np.minimum.reduce((0.037 + height, MIRROR_HEIGHT + 0.043 - height, grazing))
    mix = soft_edge(bounded, 0.19) * soft_edge(np.minimum(u, 1 - u), 0.05)
    mix *= soft_edge(np.minimum(v, 1 - v), 0.06)
    mix *= 0.18 + 0.82 * soft_edge(u - 0.175, 0.14)
    reports = {}
    candidates = (("room-only", 0.0), ("balanced", 0.37), ("sea-forward", 0.74)) if reworked else (
        ("room-only", 0.0), ("balanced", 0.62), ("sea-forward", 0.93))
    for name, weight in candidates:
        tex = optimize(direct, encoded, mix, sea_reference, uv, valid, weight) if weight else direct
        save_image(out / f"{name}-print.png", tex)
        # Reload the exact quantized file that would be sent to a printer.
        tex = load_image(out / f"{name}-print.png")
        flat = render(tex, rays)
        mirrored = render(tex, rays, 0)
        save_image(out / f"{name}-flat.png", flat)
        save_image(out / f"{name}-mirror.png", mirrored)
        predicted = sample(tex, uv[valid])
        reports[name] = {
            "mirror_rgb_mae": float(np.mean(np.abs(predicted - sea_reference[valid]))),
            "flat_rgb_mae": float(np.mean(np.abs(tex - direct))),
        }
        print(name, reports[name], flush=True)
    ideal = np.full_like(sea_reference, 0.145)
    ideal[valid] = sea_reference[valid]
    left, top, right, bottom = bbox(side)
    save_image(out / "desired-reflection.png", ideal[top:bottom, left:right])
    fields = {"room_seed": room_seed, "sea_seed": sea_seed, "crop": [crop_top, crop_bottom],
              "room_reworked": reworked,
              "camera": CAMERA.tolist(), "mirror_center": CENTER.tolist(), "paper_bounds": PAPER,
              "side_rays_hitting_print": float(valid.sum() / side.sum()), "candidates": reports}
    (out / "verification.json").write_text(json.dumps(fields, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--room", type=int, default=306)
    parser.add_argument("--sea", type=int, default=811)
    parser.add_argument("--crop-top", type=float, default=0.25)
    parser.add_argument("--crop-bottom", type=float, default=0.87)
    parser.add_argument("--reworked", action="store_true")
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--video", choices=("balanced", "sea-forward"))
    args = parser.parse_args()
    if args.video:
        video(args.out, load_image(args.out / f"{args.video}-print.png"))
    else:
        main(args.out, args.targets or args.out / "targets", args.room, args.sea,
             args.crop_top, args.crop_bottom, args.reworked)
