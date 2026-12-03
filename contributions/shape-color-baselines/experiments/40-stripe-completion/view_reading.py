"""Compare SDXL completions conditioned on two raster views of identical stripes."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
import torch

from recover import HEIGHT, MODEL, REVISION, STEPS, WIDTH, conditioning, decode, encode, model, rgb_tensor, to_image
from gradient_print import finish

VIEWS = (80, 480)


@torch.no_grad()
def main(source, output, seeds, passes):
    output.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        stripes = image.convert("RGB")
    pipe = model()
    context = conditioning(pipe, "", "")
    context["time"][:] = context["time"].new_tensor([HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH])
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    inputs = {}
    for width in VIEWS:
        view = stripes.resize((width, width * 3 // 2), Image.Resampling.LANCZOS)
        view.save(output / f"input-{width}.png")
        image = view.resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
        image.save(output / f"model-input-{width}.png")
        inputs[width] = encode(pipe, rgb_tensor(image))

    results = []
    for seed in seeds:
        noise = torch.randn((1, 4, HEIGHT // 8, WIDTH // 8),
                            generator=torch.Generator().manual_seed(seed)).to("cuda")
        for count in passes:
            start = STEPS - count
            step = pipe.scheduler.timesteps[start:start + 1]
            for width, latent in inputs.items():
                initial = pipe.scheduler.add_noise(latent, noise, step).half()
                state = finish(pipe.unet, pipe.scheduler, initial, context, start, STEPS)
                stem = f"{seed}-{count}-{width}"
                to_image(decode(pipe.vae, state)).save(output / f"{stem}.png")
                results.append(dict(seed=seed, input_width=width, steps=count, file=f"{stem}.png"))
                print(stem, flush=True)
    (output / "settings.json").write_text(json.dumps(dict(
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model=MODEL, revision=REVISION, prompt="", negative="", lora=None, steps=STEPS,
        model_size=[WIDTH, HEIGHT], results=results, peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[391, 807])
    parser.add_argument("--passes", type=int, nargs="+", default=[17, 22])
    args = parser.parse_args()
    if any(not 0 < count <= STEPS for count in args.passes):
        parser.error(f"Passes must be in [1, {STEPS}]")
    main(args.source, args.output, args.seeds, args.passes)
