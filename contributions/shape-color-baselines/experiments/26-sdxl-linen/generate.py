"""Generate neutral studio photographs for the paired color experiment."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch


PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
from gradient_print import MODEL, REVISION, model


SIZE = (1152, 704)
STEPS, GUIDANCE = 29, 6.7
PROMPT = (
    "Overhead analog editorial photograph of two identical small round unglazed stoneware coasters, "
    "side by side and evenly spaced, quiet matte gray ceramic, resting on one continuous white linen "
    "cloth across a dark wood table. Linen folds cross the space between the coasters. Diffuse neutral "
    "white daylight, contact shadows, tiny ceramic pores, subtle film grain, tactile minimalist still life."
)
NEGATIVE = (
    "text, labels, bowls, plates, cups, food, glossy, glass, metallic, hands, flowers, "
    "three coasters, overlapping objects, harsh specular reflection, illustration, 3d render, collage"
)


def main(out, seeds):
    out.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.enable_model_cpu_offload()
    settings = dict(model=MODEL, revision=REVISION, size=SIZE, steps=STEPS, guidance=GUIDANCE,
                    prompt=PROMPT, negative=NEGATIVE, seeds=seeds)
    (out / "sdxl-settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for seed in seeds:
        result = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, width=SIZE[0], height=SIZE[1],
                      num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                      generator=torch.Generator().manual_seed(seed)).images[0]
        result.save(out / f"source-{seed}.png")
        print(f"Generated source {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    main(args.out, args.seeds)
