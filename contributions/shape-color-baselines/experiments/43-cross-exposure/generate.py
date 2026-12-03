"""Share one SDXL latent between two orthogonal motion exposures."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "32-monalisa-zoom"))
from render import MODEL, REVISION, conditioning, decode, model, predict, rgb_tensor, to_image


SIZE = 640
NEGATIVE = "text, watermark, typography, border, panel, frame"
PAIRS = {
    "tide": (
        "Japanese woodblock print, a single giant breaking ocean wave in silhouette, horizontal white foam "
        "bands rolling across midnight indigo water, graphic contrast, broad shapes, handmade paper",
        "Japanese woodblock print, a grove of tall straight bamboo trunks, bright gold bamboo stems standing "
        "vertically on midnight indigo, black gaps between stems, graphic contrast, handmade paper",
        "close-up of a sheet of hand-marbled indigo and gold paper, swirling fibers, flecks, delicate printed grain",
    ),
    "signals": (
        "risograph print, huge ivory full moon centered on solid deep black behind multiple bands of red "
        "horizon mist, horizontal line texture, striking poster silhouette, clean geometry, abstract astronomy",
        "risograph print, narrow towering orange gothic cathedral windows on deep black, parallel vertical "
        "gold columns, pointed arches, striking poster silhouette, clean geometry, dark atmosphere",
        "risograph test sheet with deep soot-black ink and ivory and orange grain and minute stipple",
    ),
    "fire": (
        "woodblock print, a long white serpent in a horizontal S curve from left to right across deep "
        "black water, wide white body, white horizontal ripples, simple graphic forms, ink on black paper",
        "woodblock print, a pointed towering red-orange flame rising from the bottom on a jet black background, "
        "long vertical tongues of fire, simple graphic forms, ink on black paper",
        "art print, soot-black burnt paper and scattered hot red embers, little ivory ash marks, detailed grain",
    ),
}


def gauss_axes(size, sigma, device):
    """Transfer functions for two perpendicular Gaussian shutter paths."""
    fx = torch.fft.rfftfreq(size, device=device)[None, :]
    fy = torch.fft.fftfreq(size, device=device)[:, None]
    return tuple(torch.exp(-0.5 * (2 * torch.pi * sigma * f).square()) for f in (fx, fy))


def combine(fields, sigma, detail_weight):
    size = fields[0].shape[-1]
    x, y = gauss_axes(size, sigma, fields[0].device)
    common = x * y / 2
    high = (1 - x) * (1 - y) * detail_weight
    weights = (x - common + ((1 - x) * (1 - y) - high) / 2,
               y - common + ((1 - x) * (1 - y) - high) / 2, high)
    spectrum = sum(torch.fft.rfft2(field.float()) * weight for field, weight in zip(fields, weights))
    return torch.fft.irfft2(spectrum, s=(size, size))


def exposure(image, sigma, axis):
    x, y = gauss_axes(image.shape[-1], sigma, image.device)
    spectrum = torch.fft.rfft2(image.float()) * (x, y)[axis]
    return torch.fft.irfft2(spectrum, s=image.shape[-2:])


@torch.no_grad()
def denoise(pipe, contexts, initial, sigma, detail, method):
    state = initial.clone()
    for timestep in pipe.scheduler.timesteps:
        scores = [predict(pipe.unet, state, timestep, context) for context in contexts]
        if len(scores) == 1:
            noise = scores[0].float()
        elif method == "average":
            noise = torch.stack(scores[:2]).float().mean(0)
        else:
            noise = combine(scores, sigma / 8, detail)
        state = pipe.scheduler.step(noise, timestep, state.float(), eta=0, return_dict=False)[0].half()
    return decode(pipe.vae, state).clamp(0, 1)


def save_views(image, output, sigma):
    from PIL import Image

    output.mkdir(exist_ok=True, parents=True)
    to_image(image).save(output / "plate.png")
    with Image.open(output / "plate.png") as plate:
        pixels = rgb_tensor(plate.convert("RGB"))
    for axis, name in enumerate(("horizontal", "vertical")):
        to_image(exposure(pixels, sigma, axis)).save(output / f"{name}.png")


def main(args):
    args.output.mkdir(exist_ok=True, parents=True)
    pipe = model()
    contexts = [conditioning(pipe, prompt, NEGATIVE) for prompt in PAIRS[args.pair]]
    for context in contexts:
        context["time"][:] = context["time"].new_tensor([SIZE, SIZE, 0, 0, SIZE, SIZE])
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.scheduler.set_timesteps(args.steps, device="cuda")
    settings = dict(model=MODEL, revision=REVISION, positive=PAIRS[args.pair], negative=NEGATIVE,
                    steps=args.steps, size=SIZE, sigma=args.sigma, detail=args.detail,
                    seeds=args.seeds, methods=args.methods)
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for seed in args.seeds:
        initial = torch.randn((1, 4, SIZE // 8, SIZE // 8), generator=torch.Generator().manual_seed(seed))
        initial = initial.to("cuda", torch.float16) * pipe.scheduler.init_noise_sigma
        for method in args.methods:
            if method == "separate":
                independent = [denoise(pipe, [c], initial, args.sigma, args.detail, method) for c in contexts]
                for index, source in enumerate(independent, 1):
                    to_image(source).save(args.output / f"{seed}-prompt-{index}.png")
                plate = combine(independent, args.sigma, args.detail)
            else:
                active = contexts if args.detail > 0 and method == "joint" else contexts[:2]
                plate = denoise(pipe, active, initial, args.sigma, args.detail, method)
            save_views(plate, args.output / f"{seed}-{method}", args.sigma)
            print(f"{args.pair} {seed} {method} complete", flush=True)
    print(f"Peak allocated GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", choices=PAIRS, default="tide")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--sigma", type=float, default=20)
    parser.add_argument("--detail", type=float, default=0.65)
    parser.add_argument("--seeds", type=int, nargs="+", default=[391, 1741])
    parser.add_argument("--methods", choices=("joint", "separate", "average"), nargs="+", default=["joint"])
    main(parser.parse_args())
