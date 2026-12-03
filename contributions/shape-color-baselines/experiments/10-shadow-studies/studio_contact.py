"""Stage the unchanged sports cube beside a synchronized front-on wall camera."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/09-layer-shadows"))
from cinematic_take import ease, frame_plan, place, rigid_frame
from render import FPS, Scene, load_model, transform
from search import layer_mask, metrics, rotate

CONTROL = ROOT / ("runs/e09-layer-shadows/polish-tides/carved/readability/motion/"
                  "constrained/sports-cube/ball-panels-63")
BOARD = (1120, 600)
LEFT = 458
GUTTER = 4
INTRO_FRAMES = 24


class Bench(Scene):
    """Matte ceramic colors stay bound to the original piece IDs."""

    def shade_material(self, normals, indices, body, depth, light):
        faces = indices[body] // 2
        direction = normals[faces]
        dome = .38 + .18 * (.5 + .5 * direction[:, 2])
        fill = np.maximum(0, direction @ [-.49, -.54, .68])
        rim = np.maximum(0, direction @ [.78, .12, .61])
        surface = np.array(((217, 223, 220), (135, 151, 155), (202, 112, 69)))
        level = dome + .42 * fill + .16 * rim
        sheen = 23 * np.minimum(1, fill)**12
        return (surface[self.color[faces]] * level[:, None] + sheen[:, None]).clip(0, 255).astype(np.uint8)


def assemble(left, wall, shadow):
    """Sample a second camera's real wall pixels from the same light buffer."""
    shade = ndimage.gaussian_filter(shadow.astype(np.float32), wall.penumbra * wall.light_step,
                                    truncate=2.5)[wall.rows, wall.cols, None]
    screen = wall.background.copy()
    screen[wall.receives_shadow] = np.rint(
        (1 - shade) * screen[wall.receives_shadow] + shade * wall.ambient[wall.receives_shadow]
    ).astype(np.uint8)
    image = Image.new("RGB", BOARD, (54, 58, 62))
    image.paste(left, (0, 0))
    image.paste(Image.fromarray(screen), (LEFT + GUTTER, 0))
    return image


def cameras(model, pigment, disk):
    def bench(size, angle, projector=False):
        scene = Bench(model.n, model.faces, model.normal, pigment, size, 1, "gallery",
                      penumbra=model.penumbra, tilt=(.65, .55), projector=projector)
        scene.environment = "bronze"
        scene.wall = 2.25 * scene.n
        scene.key_disk = disk
        place(scene, angle)
        return scene

    left = bench((LEFT, BOARD[1]), (-47., 27., .0, .015, 2.42, 6.0))
    wide = bench(BOARD, (-46., 12., .11, .055, 2.36, 0.), projector=True)
    screen_size = (BOARD[0] - LEFT - GUTTER, BOARD[1])
    empty = np.zeros((0, 4, 3), dtype=np.float32)
    wall = Scene(model.n, empty, np.zeros((0, 3)), np.zeros(0, dtype=int),
                 screen_size, 1, "gallery", penumbra=model.penumbra, tilt=(.65, .55))
    wall.environment = "bronze"
    wall.key_disk = disk
    wall.wall = wide.wall
    # Orthographic camera looking straight at the receiver from downstream of the cube.
    place(wall, (0., 0., 2.25 * wall.light_slope[0], 2.25 * wall.light_slope[1], 1.09, 0.))
    return left, wide, wall


def build(output, movie):
    model = CONTROL / "cut-cube.npz"
    plan_file = CONTROL / "plan.json"
    plan = json.loads(plan_file.read_bytes())
    desc, model_scene, tags, _, targets = load_model(
        model, .10, (LEFT, BOARD[1]), 1, .76, "gallery", signed=True,
        penumbra=.29, tilt=(.65, .55), protect_thin=True, soft_normals=True)
    # Reuse the loaded geometry and override only body lighting for the studio scene.
    pieces = tags // (desc["n"] // 3)
    pigment = np.sum(pieces, axis=1) % 2
    pigment[(pieces == (-1, -1, 1)).all(axis=1)] = 2
    left, wide, wall = cameras(model_scene, pigment, plan["fixed_light_disk"])
    baseline = json.loads((CONTROL / "film/cinematic.json").read_bytes())
    baseline_casts = {row["pose"]: row["wall_sha256"] for row in baseline["checks"]}
    baseline_casts[0] = baseline["frames"][0]["mask_sha256"]

    moves = desc["moves"]
    groups, boundaries, moving, holds, _, curves, _ = frame_plan(
        moves, desc["checkpoints"], plan_file, [13] * len(moves), [0] * (len(moves) + 1), 0)
    # Peel three adjacent X layers across the frame. At equal angles this group
    # looks like a whole sculpture rotation, even though its cubies are separate.
    phase = ((np.arange(moving[1]) + 1) / (moving[1] + 1))[:, None]
    delays = np.array((.24, .12, 0.))
    curves[1] = ease(np.clip((phase - delays) / (1. - delays.max()), 0., 1.))
    output.mkdir(parents=True, exist_ok=True)
    encoder = None
    path = output / "contact-print.mp4"
    if movie:
        encoder = subprocess.Popen([
            "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{BOARD[0]}x{BOARD[1]}", "-framerate", str(FPS), "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path)], stdin=subprocess.PIPE)

    names = ("question", "soccer", "bat", "basketball")
    reports = []
    left_faces, left_normals = left.faces, left.normal
    opening = np.asarray(plan["opening_rigid"], dtype=float)
    clip_frames = 0
    margins = []

    def write_frames(frame, repetitions):
        nonlocal clip_frames
        if encoder is not None:
            for _ in range(repetitions):
                encoder.stdin.write(frame.tobytes())
                clip_frames += 1

    def draw(faces, normals, repetitions, filename=None):
        body = left.render(faces, normals)
        frame = assemble(body, wall, left.shadow)
        rows, cols = np.nonzero(left.body)
        margins.append(int(min(cols.min(), rows.min(), left.width - 1 - cols.max(), left.height - 1 - rows.max())))
        if filename:
            frame.save(output / f"{filename}.png")
        write_frames(frame, repetitions)

    try:
        for index, boundary in enumerate(boundaries):
            if boundary == 0:
                body, normals, _ = rigid_frame(left_faces, left_normals, None, opening, left.n)
                stage = wide.render(body, normals)
                stage.save(output / "lamp-cube-wall.png")
                write_frames(stage, INTRO_FRAMES)
            else:
                body, normals = left_faces, left_normals
                if index == 1:
                    wide.render(body, normals).save(output / "wide-soccer.png")
            draw(body, normals, holds[boundary], names[index])
            mask = left.wall_mask()
            if boundary in (0, boundaries[1]) and not np.array_equal(wide.shadow, left.shadow):
                raise RuntimeError("The two cuts do not have an identical wall cast")
            mask_hash = hashlib.sha256(mask.tobytes()).hexdigest()
            if mask_hash != baseline_casts[boundary]:
                raise RuntimeError(f"The held wall cast changed at pose {boundary}")
            report = dict(name=names[index], move=boundary, mask_sha256=mask_hash,
                          measured_against="ball-panels-63/film/cinematic.json",
                          wall_camera_coverage=wall_coverage(wall, left.shadow, plan["fixed_light_disk"][1]))
            if boundary in desc["checkpoints"]:
                target = targets[desc["checkpoints"].index(boundary)]
                report["wall_iou"] = float(metrics(mask[None], target[None])[0])
            reports.append(report)
            print(names[index], report, flush=True)
            if boundary == len(moves):
                break
            group, curve = groups[index], curves[index]
            selection = [layer_mask(tags, left.n, axis, layer) for axis, layer, _ in group]
            for step, fractions in enumerate(curve):
                central = step == moving[index] // 2
                if not movie and not central:
                    continue
                transit, directions = left_faces, left_normals
                for (axis, _, sign), selected, amount in zip(group, selection, fractions):
                    transit, directions = transform(transit, directions, selected, axis, sign * amount * np.pi / 2)
                if boundary == 0:
                    remaining = 1 - ease((step + 1) / len(curve))
                    transit, directions, _ = rigid_frame(transit, directions, None, remaining * opening, left.n)
                draw(transit, directions, 1, f"turn-{index + 1}" if central else None)
            for (axis, _, sign), selected in zip(group, selection):
                angle = sign * np.pi / 2
                left_faces, left_normals = transform(left_faces, left_normals, selected, axis, angle)
                tags[selected] = np.rint(rotate(tags[selected], axis, angle)).astype(tags.dtype)
    finally:
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Contact print encoding failed")
    if encoder is not None:
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], check=True)
        if clip_frames != INTRO_FRAMES + sum(moving) + sum(holds):
            raise RuntimeError("Frame count differs from the recorded motion plan")

    if np.unique(tags, axis=0).shape[0] != 27:
        raise RuntimeError("The studio control must retain 27 piece IDs")
    (output / "measurement.json").write_text(json.dumps(dict(
        source=str(model.relative_to(ROOT)), mesh_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        rigid_pieces=27, cast_checkpoints=reports, movie_frames=clip_frames, resolution=BOARD,
        closest_body_margin_pixels=min(margins), second_turn_layer_delays=delays.tolist(),
        fixed_beam=True, fixed_wall=True), indent=2), encoding="utf-8")


def wall_coverage(wall, shadow, radius):
    """Measure the cast inside the source's unchanged physical aperture."""
    y, x = np.ogrid[:wall.light_size, :wall.light_size]
    x = x / wall.light_step + wall.light_origin[0]
    z = wall.light_origin[1] - y / wall.light_step
    wall.shadow = shadow & (x*x + z*z <= (radius * wall.n)**2)
    return wall.projection_in_camera()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    build(args.output, args.movie)

