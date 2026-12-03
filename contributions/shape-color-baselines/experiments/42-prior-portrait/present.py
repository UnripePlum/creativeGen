"""Build a same-pixel poster study and unscored viewing-test stimuli."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np

PAPER, INK, SECONDARY = "#eee9df", "#1d201e", "#55534c"
BLACK = "#08090b"


def read(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def resized(im, width):
    return im.resize((width, round(width * im.height / im.width)), Image.Resampling.LANCZOS)


def centered(im, size, color=BLACK):
    background = Image.new("RGB", size, color)
    background.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    return background


def make_poster(portrait, signal, output):
    out = Image.new("RGB", (1600, 1060), PAPER)
    painter = ImageDraw.Draw(out)
    serif = ImageFont.truetype("georgia.ttf", 108)
    small = ImageFont.truetype("segoeui.ttf", 24)
    label = ImageFont.truetype("segoeuib.ttf", 24)
    painter.text((62, 44), "Look again.", font=serif, fill=INK)
    painter.text((69, 180), "Read the panels from left to right.",
                 font=small, fill=SECONDARY)

    wave = centered(resized(signal, 132), (444, 588))
    photo = centered(resized(portrait, 392), (444, 588), PAPER)
    panels = (wave, photo, wave)
    labels = ("1   What do you see?", "2   Study the photograph", "3   Look at the lines again")
    for x, caption, panel in zip((70, 578, 1086), labels, panels, strict=True):
        painter.text((x, 263), caption, font=label, fill=INK)
        out.paste(panel, (x, 308))
    painter.line((70, 940, 1530, 940), fill="#b7ad9c", width=2)
    painter.text((70, 962), "The two line panels are pixel-identical.", font=label, fill=INK)
    painter.text((70, 1004), "SDXL Base portrait  →  eight-band color guidance during SDXL denoising  →  eight RGB traces",
                 font=small, fill=SECONDARY)
    out.save(output)
    # Confirm the unchanged stimulus in the saved composition as well.
    with Image.open(output) as exported:
        left = exported.crop((70, 308, 514, 896))
        right = exported.crop((1086, 308, 1530, 896))
        if left.tobytes() != right.tobytes():
            raise ValueError("The line display changed between poster panels")


def make_stimuli(out, signal, portrait, foil):
    size = (960, 768)
    out.mkdir(parents=True, exist_ok=True)
    center = centered(resized(signal, 100), size)
    center.save(out / "lines.png")
    centered(resized(portrait, 350), size).save(out / "reference-A.png")
    centered(resized(foil, 350), size).save(out / "reference-B.png")
    digest = hashlib.sha256((out / "lines.png").read_bytes()).hexdigest()
    return dict(display_canvas=list(size), line_width=100, reference_width=350, fixed_lines_sha256=digest)


def quality(sample, proposal):
    rgb = np.asarray(sample, dtype=np.float32) / 255
    ideal = np.asarray(proposal, dtype=np.float32) / 255
    empty = ideal.max(axis=-1) < 0.012
    gap_chroma = rgb.max(axis=-1) > 0.075
    height, width = empty.shape
    bands = rgb.reshape(height, 8, width // 8, 3)
    lane_coverage = (bands.max(axis=-1).max(axis=-1) > 0.30).mean(axis=0)
    column = np.arange(width // 8)
    level = ideal.max(axis=-1).reshape(height, 8, -1)
    phase = (level * column).sum(axis=2) / level.sum(axis=2)
    step = np.abs(phase[4:] - phase[:-4])
    return dict(
        gap_residue_fraction=float(gap_chroma[empty].mean()),
        lane_coverage=lane_coverage.tolist(), phase_movement_p95=float(np.quantile(step, 0.95)),
    )


def compare_run(root):
    panels = []
    scores = {}
    for name in ("rust-73", "blue-73"):
        panels.append(("Portrait", root / "portraits" / f"{name}.png"))
        panels.append(("Rule, same color budget", root / "refined" / f"{name}-wave.png"))
        for stage, label in (("guided", "SDXL first trial"), ("refined", "SDXL refined")):
            raw = root / stage / f"{name}-sdxl.png"
            proposal = root / stage / f"{name}-internal-proposal.png"
            scores[f"{stage}-{name}"] = quality(read(raw), read(proposal))
            panels.append((label, raw))
    out = Image.new("RGB", (1000, 792), "#181a1e")
    d = ImageDraw.Draw(out)
    label = ImageFont.truetype("segoeui.ttf", 18)
    for i, (caption, path) in enumerate(panels):
        x, y = i % 4 * 250 + 10, i // 4 * 395 + 7
        d.text((x, y), caption, font=label, fill="#eeeeee")
        out.paste(resized(read(path), 226), (x, y + 29))
    out.save(root / "comparison.png")
    return scores


def main(root, target, foil_path):
    signal_path = root / "refined" / f"{target}-sdxl.png"
    portrait_path = root / "portraits" / f"{target}.png"
    signal, portrait, distractor = (read(p) for p in (signal_path, portrait_path, foil_path))
    scores = compare_run(root)
    make_poster(portrait, signal, root / "poster-study.png")
    setup = make_stimuli(root / "test", signal, portrait, distractor)
    setup.update(portrait=str(portrait_path), foil=str(foil_path), waveform=str(signal_path),
                 quality=scores, signal_sha256=hashlib.sha256(signal_path.read_bytes()).hexdigest())
    (root / "delivery.json").write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--target", default="rust-73")
    parser.add_argument("--foil", type=Path)
    args = parser.parse_args()
    main(args.run, args.target, args.foil or args.run / "foils" / "rust-1180.png")
