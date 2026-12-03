"""Sample SDXL from noise using the original stripe image in a tiny display view."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from compare_sdxl import bounds
from recognize import read, view
from recover import HEIGHT, MODEL, REVISION, STEPS, WIDTH, conditioning, decode, encode, model, predict, rgb_tensor, to_image

UPDATES = (4, 7, 10, 13, 16, 19, 22, 24, 26, 28, 29)
TRACE = (3, 9, 16, 22, 27, 30)


def observe(image, size):
    return F.interpolate(image, size, mode="bilinear", align_corners=False, antialias=True)


def response(predicted, pixels, mode, minimum_gain):
    if mode == "literal":
        return torch.ones((), device=pixels.device), 1.0
    gain = (predicted * pixels).sum() / predicted.square().sum().clamp_min(1e-6)
    gain = gain.clamp(minimum_gain, 1.0)
    if mode == "lit-only":
        # Treat the darker gaps as uncertain, analogously to an occlusion mask.
        return gain, ((pixels.amax(dim=1, keepdim=True) - 0.012) / 0.10).clamp(0, 1)
    return gain, 1.0


@torch.no_grad()
def sample(pipe, cond, initial, pixels, mode, trace, updates, minimum_gain):
    schedule = pipe.scheduler
    times = schedule.timesteps
    alphas = schedule.alphas_cumprod.to(initial.device)
    state = initial.half() * schedule.init_noise_sigma
    trace.mkdir(exist_ok=True)
    rows = []
    for index, t in enumerate(times, 1):
        result = schedule.step(predict(pipe.unet, state, t, cond).float(), t, state.float(), eta=0)
        state = result.prev_sample
        if index in updates or index in TRACE:
            clean = decode(pipe.vae, result.pred_original_sample).clamp(0, 1)
        if index in updates:
            predicted = observe(clean, pixels.shape[-2:])
            gain, valid = response(predicted, pixels, mode, minimum_gain)
            correction = valid * (pixels / gain - predicted)
            enlarged = F.interpolate(correction, (HEIGHT, WIDTH), mode="bicubic", align_corners=False)
            weight = 0.83 if index <= 24 else 0.70
            new = (clean + weight * enlarged).clamp(0, 1)
            original, revised = encode(pipe, torch.cat((clean, new))).chunk(2)
            state = state + alphas[times[index]].sqrt() * (revised - original)
            rows.append(dict(step=index, brightness=float(gain), mae=float((predicted * gain - pixels).abs().mean())))
        if index in TRACE:
            to_image(clean).save(trace / f"step-{index:02d}.png")
        if index < STEPS:
            state = state.half()
    final = decode(pipe.vae, state).clamp(0, 1)
    displayed = observe(final, pixels.shape[-2:])
    exposure, _ = response(displayed, pixels, mode, minimum_gain)
    return final, displayed * exposure, rows, float(exposure)


@torch.no_grad()
def main(source, output, widths, modes, seeds, last_update, minimum_gain):
    output.mkdir(parents=True, exist_ok=True)
    image = read(source)
    observations = {}
    for width in widths:
        scene = view(image, width, "canvas")
        y, x = bounds(width, "canvas", image.height / image.width, scene.width)
        fragment = scene.crop((x.start, y.start, x.stop, y.stop))
        fragment.save(output / f"pixels-{width}.png")
        scene.save(output / f"screen-{width}.png")
        observations[width] = rgb_tensor(fragment)

    pipe = model()
    cond = conditioning(pipe, "", "")
    cond["time"][:] = cond["time"].new_tensor([HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH])
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_slicing()
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    updates = tuple(step for step in UPDATES if step <= last_update)
    results = {}
    for seed in seeds:
        noise = torch.randn((1, 4, HEIGHT // 8, WIDTH // 8),
                            generator=torch.Generator().manual_seed(seed)).to("cuda")
        for width, target in observations.items():
            for mode in modes:
                name = f"{seed}-{width}-{mode}"
                full, match, edits, exposure = sample(pipe, cond, noise, target, mode, output / name, updates,
                                                      minimum_gain)
                to_image(full).save(output / f"{name}.png")
                to_image(match).save(output / f"{name}-observed.png")
                results[name] = dict(view=width, seed=seed, mode=mode, updates=edits, final_gain=exposure,
                                     final_view_mae=float((match - target).abs().mean()))
                print(name, results[name]["final_view_mae"], flush=True)
    (output / "settings.json").write_text(json.dumps(dict(
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model=MODEL, revision=REVISION, prompt="", negative="", lora=None,
        steps=STEPS, update_steps=updates, minimum_gain=minimum_gain, size=[WIDTH, HEIGHT], results=results,
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--widths", nargs="+", type=int, default=[80])
    parser.add_argument("--modes", nargs="+", choices=("literal", "exposure", "lit-only"),
                        default=["literal", "exposure", "lit-only"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[391, 807])
    parser.add_argument("--last-update", type=int, choices=UPDATES, default=UPDATES[-1])
    parser.add_argument("--minimum-gain", type=float, default=0.18,
                        help="Limit the brightening, using the same lower bound at all view sizes")
    args = parser.parse_args()
    if not 0 < args.minimum_gain <= 1:
        parser.error("--minimum-gain must be greater than 0 and at most 1")
    main(args.source, args.output, args.widths, args.modes, args.seeds, args.last_update, args.minimum_gain)
