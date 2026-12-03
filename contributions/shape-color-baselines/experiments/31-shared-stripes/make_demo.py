"""Present each short-context run between two copies of the shared cue."""

import argparse
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps


TARGET = (720, 560)
FPS = 24
CUE_FRAMES = 42
SHOTS = (
    ("shared.png", CUE_FRAMES),
    ("gentle-{name}-step-07.png", 11),
    ("gentle-{name}-step-21.png", 23),
    ("gentle-{name}.png", 54),
    ("shared.png", CUE_FRAMES),
)


def still(path, bounds):
    with Image.open(path) as image:
        return ImageOps.contain(image.convert("RGB"), bounds, Image.Resampling.LANCZOS)


def video(output, name):
    scenes = []
    for filename, ticks in SHOTS:
        shot = still(output / filename.format(name=name), (340, 490))
        frame = Image.new("RGB", TARGET, "#0e0f13")
        frame.paste(shot, ((frame.width - shot.width) // 2, (frame.height - shot.height) // 2))
        scenes.append((frame.tobytes(), ticks))
    assert scenes[0][0] == scenes[-1][0]

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{TARGET[0]}x{TARGET[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
        "-preset", "fast", "-g", "1", "-qp", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output / f"{name}-reveal.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for pixels, ticks in scenes:
            for _ in range(ticks):
                process.stdin.write(pixels)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"Video export failed for {name}")


def main(output):
    for name in ("mona", "pearl"):
        video(output, name)

    board = Image.new("RGB", (900, 433), "#18191d")
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype("malgun.ttf", 18)
    entries = (("같은 7줄", "shared.png"), ("모나리자", "gentle-mona.png"),
               ("진주 귀걸이를 한 소녀", "gentle-pearl.png"))
    for index, (label, filename) in enumerate(entries):
        center = 150 + 300 * index
        draw.text((center, 15), label, font=font, fill="#f4f4f6", anchor="mt")
        photo = still(output / filename, (278, 385))
        board.paste(photo, (center - photo.width // 2, 43))
    board.save(output / "comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
