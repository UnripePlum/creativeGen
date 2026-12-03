"""Rotate a single simulated light over a saved facet relief."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from generate import Facets, SIZE


FPS = 30
SIDE = 864


def azimuth_at(second):
    if second <= 2:
        return 0
    if second >= 5.1:
        return 90
    progress = (second - 2) / 3.1
    return 90 * (progress * progress * (3 - 2 * progress))


def recover_cells(geometry, height):
    offset = (geometry.shape_x - geometry.shape_y).argmax().item()
    y, x = divmod(offset, geometry.cell)
    sampled = height[y::geometry.cell, x::geometry.cell]
    other = height[x::geometry.cell, y::geometry.cell]
    return sampled > other, sampled < other, sampled == other


@torch.no_grad()
def main(source, output):
    output.mkdir(exist_ok=True, parents=True)
    filename = source / "height.npy"
    height = torch.from_numpy(np.load(filename)).to("cuda")
    settings = json.loads((source.parent / "settings.json").read_text(encoding="utf-8"))
    geometry = Facets(height.shape[0], "cuda", refine=height.shape[0] > SIZE,
                      shadow=settings.get("shadow", 0))
    endpoints = []
    flags = recover_cells(geometry, height)
    profiles = (geometry.shape_x, geometry.shape_y, torch.zeros_like(geometry.shape_x))

    def view_at(azimuth):
        cell_response = sum(geometry.render(tile, azimuth).mean() * occupied
                            for tile, occupied in zip(profiles, flags))
        return geometry.finish_cells(cell_response[None])[0]

    pooling_error = []
    for index, angle in enumerate((0, math.pi / 2), 1):
        raw = (geometry.render(height, angle) * 255).round().byte().cpu().numpy()
        with Image.open(source / f"facets-{index}.png") as original:
            endpoints.append(bool(np.array_equal(raw, np.array(original))))
        actual = geometry.measure(height, (angle,))[0]
        pooling_error.append(float((actual - view_at(angle)).abs().max()))
    if not all(endpoints) or max(pooling_error) > 1e-5:
        raise ValueError(f"Relighting failed verification {endpoints}, {pooling_error}.")

    movie = output / "single-light.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIDE}x{SIDE}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
           "-movflags", "+faststart", str(movie)]
    font = ImageFont.truetype("segoeui.ttf", 19)
    frame_times = (0, 2.50, 4.00, 5.50, 7.60)
    anchors = {round(t * FPS) for t in frame_times}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for frame_number in range(255):
            angle = azimuth_at(frame_number / FPS)
            response = view_at(math.radians(angle))
            gray = (response.pow(.82) * 255).round().byte().cpu().numpy()
            plate = Image.fromarray(gray).resize((720, 720), Image.Resampling.LANCZOS)
            frame = Image.new("RGB", (SIDE, SIDE), (17, 17, 19))
            frame.paste(plate.convert("RGB"), (72, 54))
            draw = ImageDraw.Draw(frame)
            draw.text((72, 803), "LIGHT AZIMUTH", fill=(186, 184, 181), font=font)
            draw.text((792, 803), f"{angle:04.1f}°", anchor="ra", fill=(243, 240, 232), font=font)
            if frame_number in anchors:
                frame.save(output / f"frame-{frame_number:03}.png")
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg failed to encode the light sweep.")
    (output / "verification.json").write_text(json.dumps(
        dict(height_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
             endpoints_equal=endpoints, maximum_pooling_error=pooling_error,
             frames=255, fps=FPS, duration=255 / FPS,
             source=str(source), light_angles=[0, 90], display_gamma=.82), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
