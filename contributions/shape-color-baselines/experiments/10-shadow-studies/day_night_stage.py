"""Render two perpendicular projections of the daylight clock study."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clock_cubies import SIZE, rotated
from clock_sky import aperture, celestial, clock_masks
from corner_stage import Corner
from hourglass_stage import sculpture
from search import rotate


class DayNightRoom(Corner):
    wall_magnification = (1., 1.58)
    wall_tints = ((197., 155., 96.), (186., 201., 206.))

    def __init__(self, faces, normals, tags, size, arc, radius):
        self.arc, self.radius = arc, radius
        super().__init__(48, faces, normals, tags, size, 90., False, 46., 10., 2.02,
                         False, 0., 0., "limestone", 1.94, 0.,
                         windows=(((0., 0.), (.40, .40), False),
                                  ((0., 0.), (.15, .36), True)), tilt=(0., 0.))
        self.penumbra = .073
        self.capture_light = True

    def light_window(self, xy, index):
        if index == 0:
            return super().light_window(xy, index)
        x, z = np.moveaxis(xy / self.n, -1, 0)
        # With the side lamp rotation, its receiving wall mirrors local Y.
        # The sky mask and both lamps stay fixed as the cube turns.
        return aperture(-x, z, self.arc, self.radius).astype(float)

    def on_wall(self, x, z, index):
        p = np.asarray([x*self.n, self.receiver_depth, z*self.n])
        return tuple(self.view_coordinates(rotate(p[None], 2, -self.beams[index]*np.pi/180))[0, :2])

    def prepare_canvas(self):
        super().prepare_canvas()
        image = Image.fromarray(self.background.clip(0, 255).astype("uint8"))
        draw = ImageDraw.Draw(image)
        font_size = max(10, self.height//44)
        try:
            font = ImageFont.truetype("segoeui.ttf", font_size)
        except OSError:
            font = ImageFont.load_default(size=font_size)
        for hour in range(12):
            a = np.pi*hour/6
            u, v = np.sin(a), np.cos(a)
            start = .288 if hour % 3 == 0 else .323
            draw.line((self.on_wall(u*start, v*start, 0), self.on_wall(u*.347, v*.347, 0)),
                      fill=(120, 108, 83), width=max(1, self.height//270))
            if hour % 3 == 0:
                draw.text(self.on_wall(u*.394, v*.394, 0), str(hour or 12),
                          font=font, anchor="mm", fill=(141, 123, 91))
        draw.line((self.on_wall(-.295, 0, 1), self.on_wall(.295, 0, 1)),
                  fill=(108, 127, 134), width=max(1, self.height//320))
        for left, right, z in ((-.20, .24, -.037), (-.17, .135, -.078), (-.093, .14, -.116)):
            draw.line((self.on_wall(left, z, 1), self.on_wall(right, z, 1)), fill=(64, 78, 84))
        self.background = np.asarray(image).astype(np.float32)


def run(asset, output, size, movie):
    output.mkdir(parents=True, exist_ok=True)
    hand, stencil = clock_masks()
    with np.load(asset) as data:
        faces, normals, tags, _ = sculpture(data, (stencil, hand, stencil))
        arc, radius = float(data["arc"]), float(data["radius"])
    room = DayNightRoom(faces, normals, tags, size, arc, radius)
    original_hand = Image.fromarray(hand)
    x_origin, z_origin = room.light_origin
    unit = np.arange(room.light_size) / room.light_step
    xx = (x_origin+unit)/room.n
    zz = (z_origin-unit)/room.n
    side_window = aperture(-xx[None, :], zz[:, None], arc, radius)
    centered = (np.arange(SIZE)+.5-SIZE/2)*room.n/SIZE
    clock_rows = np.rint((z_origin+centered)*room.light_step).astype(int)
    clock_cols = np.rint((centered-x_origin)*room.light_step).astype(int)
    history = []

    def show(turn, audit=False):
        moved, directions = faces.copy(), normals.copy()
        for part, angle in enumerate((np.pi*turn, -np.pi*(1+turn/2))):
            subset = tags == part
            moved[subset] = rotate(faces[subset].reshape(-1, 3), 1, angle).reshape(-1, 4, 3)
            directions[subset] = rotate(normals[subset], 1, angle)
        points = room.view_coordinates(moved.reshape(-1, 3))[:, :2]
        margin = float(np.min(np.r_[points.min(axis=0), np.asarray(size)-points.max(axis=0)]))
        assert margin > 5
        image = room.render(moved, directions, audit=audit)
        if audit:
            left, right = room.light_rasters
            cast_hand = (left >= room.receiver_depth)[np.ix_(clock_rows, clock_cols)]
            expected_hand = rotated(original_hand, 2*turn)
            shape = (right >= room.receiver_depth) & side_window
            goal = celestial(-xx[None, :], zz[:, None], turn, arc, radius) & side_window
            union = (shape | goal).sum()
            overlap = float((shape & goal).sum()/union) if union else 1.
            history.append(dict(turn=turn, margin=margin, hand_overlap=float(
                (cast_hand & expected_hand).sum()/(cast_hand | expected_hand).sum()),
                sky_overlap=overlap, sky_pixels=int(shape.sum()),
                visibility=room.visible_projection.copy(),
                coverage=room.projection_coverage.copy()))
        return image

    times = (0., .43, 1., 1.62, 2., 2.43, 3., 3.62, 4.)
    images = [show(t, audit=True) for t in times]
    for i, frame in enumerate(images):
        frame.save(output / f"pose-{i}.jpg", quality=94)
    contact = Image.new("RGB", (1280, 540), (17, 21, 26))
    for i, frame in enumerate(images[1:4] + images[5:8]):
        contact.paste(frame.resize((420, 236), Image.Resampling.LANCZOS),
                      ((i % 3)*425+4, (i//3)*270+15))
    contact.save(output / "sun-and-moon.jpg", quality=95)
    print(history, flush=True)
    assert min(row["hand_overlap"] for row in history) > .92
    assert min(min(row["visibility"]+row["coverage"]) for row in (history[1], history[2], history[5], history[6])) > .96
    assert max(history[i]["sky_pixels"] for i in (0, 4, 8)) < 20
    frames = 0
    if movie:
        destination = output / "day-night.mp4"
        encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo",
                                    "-pix_fmt", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
                                    "-framerate", "24", "-i", "-", "-an", "-c:v", "libx264",
                                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)],
                                   stdin=subprocess.PIPE)
        try:
            for i in range(144):
                encoder.stdin.write(show(i/36).tobytes())
                frames += 1
        finally:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoding failed")
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(destination), "-f", "null", "-"], check=True)
    (output / "verification.json").write_text(json.dumps(dict(
        samples=history, frames=frames, asset=asset.name), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, nargs=2, default=(1008, 566))
    parser.add_argument("--movie", action="store_true")
    args = parser.parse_args()
    run(args.asset, args.output, tuple(args.size), args.movie)
