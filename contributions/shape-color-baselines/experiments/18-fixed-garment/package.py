"""Assemble a local exhibit without changing the validated source pixels."""

import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


def png_url(data):
    return "data:image/png;base64," + b64encode(data).decode("ascii")


def path_url(path):
    return png_url(path.read_bytes())


def package(run, mask_name="garment-mask.png", title="한 벌", subject="옷", file="one-sweater.html"):
    mask = np.asarray(Image.open(run / mask_name)) > 0
    height, width = mask.shape
    trace = json.loads((run / "sdxl-probe.json").read_text(encoding="utf-8"))
    images = {key: path_url(run / file) for key, file in (
        ("neutral","neutral.png"), ("soft","cyan-soft.png"), ("cyan","cyan.png")
    )}
    neutral = np.asarray(Image.open(run / "neutral.png"))
    for label in ("cyan", "cyan-soft"):
        other = np.asarray(Image.open(run / f"{label}.png"))
        if not np.array_equal(neutral[mask], other[mask]):
            raise ValueError(f"Fixed pixels differ in {label}")
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    overlay[..., :3] = 118
    overlay[..., 3] = (~mask).astype(np.uint8) * 255
    packed = BytesIO()
    Image.fromarray(overlay).save(packed, format="PNG")
    images["overlay"] = png_url(packed.getvalue())
    probe = {step: dict(
        images=[path_url(run / f"sdxl-{step}-{s}.png") for s in ("neutral", "cyan")],
        delta=row["cyan_minus_neutral"][0],
    ) for step, row in trace["results"].items()}
    payload = json.dumps(dict(images=images, probe=probe, pixels=int(mask.sum()), subject=subject),
                         separators=(",", ":"))
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8-sig")
    replacements = {"__TITLE__": escape(title), "__SUBJECT__": escape(subject),
                    "__WIDTH__": str(width), "__HEIGHT__": str(height)}
    for key, value in replacements.items():
        template = template.replace(key, value)
    (run / file).write_text(template.replace("__DATA__", payload), encoding="utf-8")
    gap, rim = 14, 14
    panel = Image.new("RGB", (width*2 + 2*rim + gap, height + 2*rim), "#242424")
    for i, label in enumerate(("neutral", "cyan")):
        panel.paste(Image.open(run / f"{label}.png"), (rim + i*(width + gap), rim))
    panel.save(run / "first-look.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--mask", default="garment-mask.png")
    parser.add_argument("--title", default="한 벌")
    parser.add_argument("--subject", default="옷")
    parser.add_argument("--file", default="one-sweater.html")
    args = parser.parse_args()
    package(args.run, args.mask, args.title, args.subject, args.file)
