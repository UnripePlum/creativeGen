"""Generate an original garment photograph for the color-constancy study."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
from gradient_print import MODEL, REVISION, model


STAGES = (
    {
        "name": "knit",
        "seeds": (225, 603, 1180, 2804),
        "prompt": (
            "Real casual indoor phone photo, tight off-center crop of a hanging striped knit sweater, "
            "broad alternating pale periwinkle blue and dark muted bronze-brown horizontal bands, "
            "wool ribbing and soft drape, bright hazy taupe area at right edge, shadow at left, "
            "unclear illumination, slightly overexposed near the shoulder, unedited realistic photograph"
        ),
    },
    {
        "name": "silk",
        "seeds": (715, 1679, 2701, 3985),
        "prompt": (
            "Unedited phone photo of a hanging vintage striped silk blouse in a fitting room, crop from "
            "neckline to waist, wide silvery lavender-blue bands alternating with muted dark umber bands, "
            "subtle ribbed weave and fabric folds, blown-out beige blur in one corner, dim indirect light, "
            "no visible lamp or window, realistic natural photograph"
        ),
    },
)
NEGATIVE = (
    "human, body, face, hands, text, logo, brand, watermark, collage, split screen, illustration, "
    "3d render, color swatches, solid colored garment, multiple garments"
)
WIDTH, HEIGHT = 672, 896
STEPS = 27
GUIDANCE = 6.2


def main(out):
    raw_dir = out / "samples"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.enable_model_cpu_offload()
    for stage in STAGES:
        for seed in stage["seeds"]:
            image = pipe(
                prompt=stage["prompt"], negative_prompt=NEGATIVE, width=WIDTH, height=HEIGHT,
                num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                generator=torch.Generator().manual_seed(seed),
            ).images[0]
            path = raw_dir / f'{stage["name"]}-{seed}.png'
            image.save(path)
            print(path.name, flush=True)
    run = dict(model=MODEL, revision=REVISION, stages=STAGES, negative_prompt=NEGATIVE,
               image_size=[WIDTH, HEIGHT], inference_steps=STEPS, guidance_scale=GUIDANCE)
    (out / "settings.json").write_text(json.dumps(run, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
