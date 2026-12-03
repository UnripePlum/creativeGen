"""Export a zoom demonstration using identical artwork pixels at both scales."""

import argparse
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps


CANVAS = (960, 768)
FPS = 30


def frame(image, width):
    inset = ImageOps.contain(image, (width, CANVAS[1]), Image.Resampling.LANCZOS)
    result = Image.new("RGB", CANVAS, "#111215")
    result.paste(inset, ((CANVAS[0] - inset.width) // 2, (CANVAS[1] - inset.height) // 2))
    return result


def scale_sequence(thumbnail_width, zoom_frames=13):
    yield from [thumbnail_width] * 45
    for index in range(zoom_frames):
        yield round(thumbnail_width * (480 / thumbnail_width) ** (index / (zoom_frames - 1)))
    yield from [480] * 75
    for index in range(zoom_frames):
        yield round(480 * (thumbnail_width / 480) ** (index / (zoom_frames - 1)))
    yield from [thumbnail_width] * 45


def write_video(picture, filename, thumbnail_width, zoom_frames=13):
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{CANVAS[0]}x{CANVAS[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-g", "1",
        "-preset", "fast", "-qp", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(filename),
    ]
    previous_width = None
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for width in scale_sequence(thumbnail_width, zoom_frames):
            if width != previous_width:
                pixels = frame(picture, width).tobytes()
                previous_width = width
            process.stdin.write(pixels)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Zoom clip could not be encoded")


def main(artwork, output, striped_control=None, thumbnail_width=72):
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(artwork, output / "artwork.png")
    with Image.open(artwork) as source:
        picture = source.convert("RGB")
    frame(picture, thumbnail_width).save(output / "small.png")
    frame(picture, 480).save(output / "large.png")
    write_video(picture, output / "zoom.mp4", thumbnail_width)

    if striped_control is not None:
        with Image.open(striped_control) as control:
            frame(control.convert("RGB"), thumbnail_width).save(output / "control-small.png")
            frame(control.convert("RGB"), 480).save(output / "control-large.png")

    sheet = Image.new("RGB", (770, 670), "#111215")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("malgun.ttf", 18)
    for name, width, center_x in (("작게", thumbnail_width, 105), ("확대", 400, 475)):
        image = ImageOps.contain(picture, (width, 600), Image.Resampling.LANCZOS)
        draw.text((center_x, 19), name, font=font, fill="#ededee", anchor="mt")
        sheet.paste(image, (center_x - image.width // 2, 53 + (600 - image.height) // 2))
    sheet.save(output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--thumbnail-width", type=int, default=72)
    args = parser.parse_args()
    main(args.image, args.output, args.control, args.thumbnail_width)
