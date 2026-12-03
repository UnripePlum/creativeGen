"""Extract the recorded SDXL checkpoints for the presentation replay."""

import argparse
from pathlib import Path

from PIL import Image


SIZE = (640, 512)
BRANCHES = ("start-A", "start-B", "A-then-B", "no-surround")
STAGES = (5, 12, 19)


def package(out):
    frames = out / "replay"
    frames.mkdir(exist_ok=True)
    w, h = SIZE
    for step in STAGES:
        board = Image.open(out / f"world-step-{step:02d}.png")
        for idx, name in enumerate(BRANCHES):
            x = (idx % 2) * (w + 14)
            y = (idx // 2) * (h + 37)
            board.crop((x, y, x + w, y + h)).save(frames / f"{name}-{step:02d}.png")
    pair = Image.new("RGB", (2 * w + 14, h), "#252626")
    for idx, name in enumerate(BRANCHES[:2]):
        pair.paste(Image.open(out / f"world-{name}.png"), (idx * (w + 14), 0))
    pair.save(out / "world-pair.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    package(parser.parse_args().out)
