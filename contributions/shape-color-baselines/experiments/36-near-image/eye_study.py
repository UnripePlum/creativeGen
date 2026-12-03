"""Use the same rough outline to get simpler and more legible SDXL-generated forms."""

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/32-monalisa-zoom"))

from diffusers import StableDiffusionXLImg2ImgPipeline
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
import torch

from render import MODEL, REVISION, model

WIDTH, HEIGHT = 768, 1152
SHAPES = {
    "engraved": "On pure black, one luminous single open eye symbol, crystalline white contour line and large hollow circular iris, eye drawn with white engraving lines and charcoal, minimal screenprint, no face, no background texture, centered, floating in void",
    "phosphor": "Black and white vector eye icon. Single centered almond shape outline and white circle for iris with a black centered pupil, crisp readable contours, flat blank black background, no eyelashes or facial marks, isolated optical-symbol design",
}
NEGATIVE = "face, brows, realistic skin, eyebrows, image border, concentric rings outside the eye, letters, logos, rainbow, clutter, cyan, white background"


def sketch():
    image = Image.new("RGB", (WIDTH, HEIGHT), "#000000")
    draw = ImageDraw.Draw(image)
    t = np.linspace(0, 1, 140)[:, None]
    top = np.array([(92,480),(240,250),(535,253),(676,480)])
    bottom = np.array([(92,480),(240,695),(535,696),(676,480)])
    for edge in (top, bottom):
        curve = (1-t)**3*edge[0] + 3*t*(1-t)**2*edge[1] + 3*t*t*(1-t)*edge[2] + t**3*edge[3]
        draw.line([tuple(point) for point in np.rint(curve).astype(int)], fill="#b6b6b6", width=10)
    for radius, color, width in ((101, "#9a9a9a", 9), (45, "#707070", 5)):
        draw.ellipse((384-radius, 480-radius, 384+radius, 480+radius), outline=color, width=width)
    return image.filter(ImageFilter.GaussianBlur(2.2))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    initial = sketch()
    initial.save(output / "input-outline.png")
    pipe = model(StableDiffusionXLImg2ImgPipeline)
    pipe.enable_model_cpu_offload()
    records = []
    for label, prompt in SHAPES.items():
        for seed in (81, 221):
            for strength in (0.47, 0.63):
                image = pipe(prompt=prompt, negative_prompt=NEGATIVE, image=initial,
                             strength=strength, num_inference_steps=34, guidance_scale=6.0,
                             generator=torch.Generator().manual_seed(seed)).images[0]
                filename = f"{label}-{seed}-{round(strength*100)}.png"
                image.save(output / filename)
                records.append(dict(file=filename, prompt=prompt, seed=seed, strength=strength))
                print(filename, flush=True)
    provenance = dict(model=MODEL, revision=REVISION, steps=34, guidance=6.0, negative=NEGATIVE,
                      input="input-outline.png", records=records)
    (output / "settings.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
