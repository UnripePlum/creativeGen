"""Generate photographic SDXL targets for the cylindrical mirror study."""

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

PROMPTS = {
    "room": (
        "Fine art architectural photograph of a small windowless concrete room, one antique dark wooden "
        "chair clearly silhouetted on the LEFT third of the image, the right two thirds are empty, "
        "plain matte limewashed warm grey back wall, flat concrete floor, a strong horizontal seam "
        "separates wall and floor halfway up the image, no visible side walls, straight-on perspective, "
        "soft indirect overcast light, muted warm grey, subtle analog grain, quiet museum photography"
    ),
    "sea": (
        "Large-format film photograph from the coast looking straight out at an empty open ocean, "
        "precise straight horizon halfway up the frame, textured dark slate ocean with short thin bands "
        "of white sea foam in the bottom foreground, pale muted beige cloudy sky, calm distance, "
        "windy sea foreground, subtle natural low saturation, no land, authentic photographic detail"
    ),
}
SIZES = {"room": (896, 640), "sea": (640, 768)}
SEEDS = {"room": (306, 417, 521, 709), "sea": (110, 811, 917)}
NEGATIVE = "illustration, painting, digital art, 3D render, frame, writing, people, collage, window, sunlight beams"
STEPS = 26
GUIDANCE = 6.0
SURF_PROMPT = (
    "Real coastal film photograph looking out to sea, one distinct deep turquoise ocean wave rising and "
    "breaking with white spray from left to right in foreground, dark teal water, straight distant horizon, "
    "pale overcast sky on upper third, no land visible, natural cool light, realistic sea foam, clear scene"
)


def main(out, surf):
    out.mkdir(parents=True, exist_ok=True)
    pipe = model()
    pipe.enable_model_cpu_offload()
    scenes = {"sea": SURF_PROMPT} if surf else PROMPTS
    seeds = {"sea": (224, 642)} if surf else SEEDS
    for scene, prompt in scenes.items():
        width, height = SIZES[scene]
        for seed in seeds[scene]:
            result = pipe(
                prompt=prompt, negative_prompt=NEGATIVE, width=width, height=height,
                num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                generator=torch.Generator().manual_seed(seed),
            ).images[0]
            result.save(out / f"{scene}-{seed}.png")
            print(f"{scene}-{seed}", flush=True)
    settings = dict(model=MODEL, revision=REVISION, prompts=scenes, negative=NEGATIVE,
                    sizes=SIZES, seeds=seeds, steps=STEPS, guidance=GUIDANCE)
    name = "surf-settings.json" if surf else "settings.json"
    (out / name).write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--surf", action="store_true")
    args = parser.parse_args()
    main(args.out, args.surf)
