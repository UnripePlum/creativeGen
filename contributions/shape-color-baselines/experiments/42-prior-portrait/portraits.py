"""Make two matched pairs of original portrait photographs with SDXL Base."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "40-stripe-completion"))
from recover import HEIGHT, MODEL, REVISION, STEPS, WIDTH, conditioning, decode, model, to_image
from gradient_print import finish

PROMPTS = {
    "rust": (
        "An editorial color portrait photograph of an adult woman with a short dark auburn bob and a "
        "charcoal turtleneck, chest up, head slightly tilted and turned three quarters, one side of "
        "her face lit by soft window light. Muted burnt orange studio backdrop, calm expression, "
        "natural skin texture, professional studio portrait, 85 mm lens."
    ),
    "blue": (
        "An editorial color portrait photograph of an adult woman with dark curly hair swept to one side "
        "and a navy blue shirt, chest up, head slightly tilted and turned three quarters, one side of "
        "her face lit by soft window light. Muted pale gold studio backdrop, calm expression, "
        "natural skin texture, professional studio portrait, 85 mm lens."
    ),
}
NEGATIVE = "text, watermark, letters, illustration, painted face, heavy makeup, sunglasses, blurry eyes"


@torch.inference_mode()
def generate(output, seeds, styles):
    output.mkdir(parents=True, exist_ok=True)
    pipe = model()
    prompts = {name: PROMPTS[name] for name in styles}
    contexts = {name: conditioning(pipe, prompt, NEGATIVE) for name, prompt in prompts.items()}
    for context in contexts.values():
        context["time"][:] = context["time"].new_tensor([HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH])
    pipe.unet.to("cuda").eval()
    pipe.vae.to("cuda", dtype=torch.float32).eval()
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    for name, context in contexts.items():
        for seed in seeds:
            noise = torch.randn((1, 4, HEIGHT // 8, WIDTH // 8), dtype=torch.float16,
                                generator=torch.Generator().manual_seed(seed)).to("cuda")
            final = finish(pipe.unet, pipe.scheduler, noise * pipe.scheduler.init_noise_sigma, context, 0, STEPS)
            to_image(decode(pipe.vae, final)).save(output / f"{name}-{seed}.png")
            print(name, seed, flush=True)
    (output / "settings.json").write_text(json.dumps(dict(
        model=MODEL, revision=REVISION, prompts=prompts, negative=NEGATIVE, seeds=seeds,
        size=[WIDTH, HEIGHT], steps=STEPS,
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[73, 431])
    parser.add_argument("--styles", choices=tuple(PROMPTS), nargs="+", default=list(PROMPTS))
    args = parser.parse_args()
    generate(args.output, args.seeds, args.styles)
