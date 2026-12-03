"""Use SDXL to integrate the encoded curves into a photographic room."""

import argparse
from pathlib import Path

from PIL import Image
import torch

from targets import NEGATIVE, model
from diffusers import StableDiffusionXLImg2ImgPipeline


PROMPT = (
    "Architectural film photograph, sparse windowless concrete gallery, wooden chair at left, "
    "a broad semicircular dark arc of mineral deposits on the right wall, subtle damp concrete stains, "
    "pale smooth concrete floor, quiet soft light, minimalist documentary photography"
)


def main(out):
    source = Image.open(out / "sea-forward-print.png").convert("RGB").resize((896, 640))
    pipe = model(StableDiffusionXLImg2ImgPipeline)
    pipe.enable_model_cpu_offload()
    for seed, strength in ((1301, .25), (1302, .39), (1303, .50)):
        result = pipe(
            prompt=PROMPT, negative_prompt=NEGATIVE, image=source, num_inference_steps=32,
            strength=strength, guidance_scale=5.4, generator=torch.Generator().manual_seed(seed),
        ).images[0]
        result.save(out / "targets" / f"room-{seed}.png")
        print(f"Room {seed}, img2img strength {strength}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
