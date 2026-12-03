"""Make title-free, fixed-duration videos for two first-impression conditions."""

import argparse
from pathlib import Path
import subprocess

from PIL import Image


FPS = 30
LEAD, EXPOSURE, TAIL = 18, 60, 30


def export(still, video):
    with Image.open(still) as source:
        image = source.convert("RGB")
    background = Image.new("RGB", image.size, image.getpixel((0, 0)))
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{image.width}x{image.height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
        "-g", "1", "-qp", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video),
    ]
    segments = ((background.tobytes(), LEAD), (image.tobytes(), EXPOSURE), (background.tobytes(), TAIL))
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for pixels, frames in segments:
            for _ in range(frames):
                process.stdin.write(pixels)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"Could not export {video}")


def main(packet):
    clips = packet / "timed"
    clips.mkdir(exist_ok=True)
    for tag in ("H5", "K8"):
        export(packet / "stills" / f"{tag}.png", clips / f"{tag}.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("packet", type=Path)
    main(parser.parse_args().packet)
