"""Probe a frozen SDXL Base with only the rendered RGB waveform as evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "32-monalisa-zoom"))
from render import MODEL, REVISION, conditioning, decode, encode, model, predict, rgb_tensor, to_image

WIDTH, HEIGHT = 672, 1008
BANDS, ROWS = 12, 18
STRIPE_GAIN = 0.35
STEPS = 30
UPDATES = (5, 8, 11, 14, 17, 20, 23, 26, 28, 29)


def observations(source):
    with Image.open(source) as image:
        artwork = image.convert("RGB")
    strokes = rgb_tensor(artwork.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
    mask = strokes.amax(dim=1, keepdim=True) > 32 / 255
    # Each broad grid cell integrates one stripe and a square section of the source.
    # Undo the known display gain only. Color and arrangement come from the PNG.
    decoded = F.adaptive_avg_pool2d(rgb_tensor(artwork), (ROWS, BANDS)) / STRIPE_GAIN
    return strokes, mask, decoded.clamp(0, 1)


def low_resolution(image):
    return F.adaptive_avg_pool2d(image, (ROWS, BANDS))


def correct(image, mode, strokes, mask, grid):
    if mode == "literal":
        return torch.where(mask, image.lerp(strokes, 0.83), image)
    residual = grid - low_resolution(image)
    smooth = F.interpolate(residual, (HEIGHT, WIDTH), mode="bilinear", align_corners=False)
    return (image + 0.94 * smooth).clamp(0, 1)


@torch.no_grad()
def recover(pipe, context, noise, mode, strokes, mask, grid, trace):
    schedule = pipe.scheduler
    times = schedule.timesteps
    alphas = schedule.alphas_cumprod.to(noise.device)
    state = (noise * schedule.init_noise_sigma).half()
    for index, t in enumerate(times, 1):
        result = schedule.step(predict(pipe.unet, state, t, context).float(), t, state.float(), eta=0)
        state = result.prev_sample
        if mode != "no-input" and index in UPDATES:
            clean = decode(pipe.vae, result.pred_original_sample).clamp(0, 1)
            proposal = correct(clean, mode, strokes, mask, grid)
            encoded, adjusted = encode(pipe, torch.cat((clean, proposal))).chunk(2)
            state = state + alphas[times[index]].sqrt() * (adjusted - encoded)
        if trace is not None and index in (4, 12, 21):
            to_image(decode(pipe.vae, result.pred_original_sample)).save(trace / f"step-{index:02d}.png")
        if index < STEPS:
            state = state.half()
    return decode(pipe.vae, state).clamp(0, 1)


@torch.no_grad()
def main(source, output, seeds, modes, prompt):
    output.mkdir(parents=True, exist_ok=True)
    strokes, mask, grid = observations(source)
    to_image(strokes).save(output / "input-stripes.png")
    to_image(grid).resize((WIDTH, HEIGHT), Image.Resampling.NEAREST).save(output / "input-grid.png")
    pipe = model()
    context = conditioning(pipe, prompt, "")
    context["time"][:] = context["time"].new_tensor([HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH])
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_slicing()
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    entries = {}
    for seed in seeds:
        noise = torch.randn((1, 4, HEIGHT // 8, WIDTH // 8),
                            generator=torch.Generator().manual_seed(seed)).to("cuda")
        for mode in modes:
            name = f"{seed}-{mode}"
            trace = output / name if mode != "no-input" else None
            if trace is not None:
                trace.mkdir(exist_ok=True)
            image = recover(pipe, context, noise, mode, strokes, mask, grid, trace)
            to_image(image).save(output / f"{name}.png")
            entries[name] = {
                "stroke_mae": (image - strokes).abs().masked_select(mask).mean().item(),
                "grid_mae": (low_resolution(image) - grid).abs().mean().item(),
            }
            print(name, entries[name], flush=True)
    (output / "settings.json").write_text(json.dumps(dict(
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model=MODEL, revision=REVISION, prompt=prompt, negative="", lora=None,
        dims=[WIDTH, HEIGHT], grid=[BANDS, ROWS], stripe_gain=STRIPE_GAIN,
        steps=STEPS, updates=UPDATES, seeds=seeds, modes=modes,
        stroke_coverage=mask.float().mean().item(), results=entries,
        peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[391, 807])
    parser.add_argument("--modes", nargs="+", choices=("no-input", "literal", "integrated"),
                        default=["no-input", "literal", "integrated"])
    parser.add_argument("--prompt", default="")
    args = parser.parse_args()
    main(args.source, args.output, args.seeds, args.modes, args.prompt)
