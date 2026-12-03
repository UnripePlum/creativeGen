"""Use cached SDXL to turn the calibrated guide into a photographed workbench."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import torch


PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))

from diffusers import StableDiffusionXLInpaintPipeline
from gradient_print import MODEL, REVISION, model
from render import CENTERS, RADIUS, SIZE, verify


PROMPT = (
    "Overhead still life photograph of two small round matte clay specimens on the same continuous "
    "sheet of ivory paper on a black workbench. Strong amber studio spotlight left, cyan blue spotlight right. "
    "Light crosses white cotton and neutral paint chips. Tactile fibers, stone textures, directional cast shadows, "
    "analog editorial photograph."
)
NEGATIVE = "CGI, vector art, diagram, text, lens flare, mosaic, colored glass, glossy clay, duplicate coins, halos"
STRENGTH, STEPS, GUIDANCE = .68, 29, 6.4


def main(out, seeds):
    reference = Image.open(out / "two-lights-guide.png").convert("RGB")
    original = np.asarray(reference)
    keep = Image.new("L", SIZE)
    draw = ImageDraw.Draw(keep)
    for x, y in CENTERS:
        draw.ellipse((x-RADIUS-2, y-RADIUS-2, x+RADIUS+2, y+RADIUS+8), fill=255)
    subject = np.asarray(keep) != 0
    inpaint = Image.fromarray(np.where(subject, 0, 255).astype(np.uint8))
    distance = distance_transform_edt(~subject)
    blend = np.clip(distance / 10, 0, 1)
    blend = (blend * blend * (3 - 2 * blend))[..., None]

    pipe = model(StableDiffusionXLInpaintPipeline)
    pipe.enable_model_cpu_offload()
    settings = {
        "model": MODEL, "revision": REVISION, "seeds": seeds, "prompt": PROMPT, "negative": NEGATIVE,
        "strength": STRENGTH, "steps": STEPS, "guidance": GUIDANCE,
        "protected_pixels": int(subject.sum()),
    }
    (out / "photo-settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for seed in seeds:
        generated = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, image=reference, mask_image=inpaint,
                         width=SIZE[0], height=SIZE[1], strength=STRENGTH, guidance_scale=GUIDANCE,
                         num_inference_steps=STEPS, generator=torch.Generator().manual_seed(seed)).images[0]
        rgb = np.asarray(generated).astype(np.float32)
        final = np.rint(original + blend * (rgb - original)).astype(np.uint8)
        assert np.array_equal(original[subject], final[subject])
        verify(final)
        Image.fromarray(final).save(out / f"photo-{seed}.png")
        print(f"Rendered photo {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    main(args.out, args.seeds)
