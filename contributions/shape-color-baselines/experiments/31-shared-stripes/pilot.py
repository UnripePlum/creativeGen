"""Decode the same sparse color measurements under two SDXL text conditions."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
from gradient_print import MODEL, REVISION, decode, model, predict, to_image


WIDTH, HEIGHT = 704, 1024
BANDS, ROWS = 7, 40
SEED, STEPS = 94, 28
UPDATE_STEPS = (10, 14, 18, 22, 25, 27)
FRAME_STEPS = (7, 14, 21, 28)
STRENGTHS = (0.40, 0.78)
MEMORY_STEPS = 14
MEMORY_UPDATES = (10, 14, 18, 22, 24)
MEMORY_STRENGTH = 0.55
NEUTRAL = ("An old European oil painting of a woman, a subtle expression, softly rendered pigments, "
           "flat painted panel viewed straight on.")
PROMPTS = {
    "mona": "Mona Lisa by Leonardo da Vinci",
    "pearl": (
        "Girl with a Pearl Earring by Johannes Vermeer, full image of the original Dutch oil painting. "
        "Blue and golden headscarf, girl looking back over her shoulder, face in the upper third, "
        "one bright pearl earring, ochre jacket, deep dark background. Straight-on edge-to-edge view of the painting."
    ),
}
NEGATIVES = {"mona": None, "pearl": "picture frame, museum wall, gallery interior, angled photograph, glass glare, lettering"}


@torch.no_grad()
def text_conditions(pipe, include_neutral):
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    conditions = {}
    time_ids = torch.tensor([[HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH]] * 2, dtype=torch.float16, device="cuda")
    prompts = {**PROMPTS, "neutral": NEUTRAL} if include_neutral else PROMPTS
    for name, prompt in prompts.items():
        pos, neg, pooled, neg_pooled = pipe.encode_prompt(prompt, negative_prompt=NEGATIVES.get(name), device="cuda")
        conditions[name] = dict(tokens=torch.cat((neg, pos)), text=torch.cat((neg_pooled, pooled)), time=time_ids)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    return conditions


def measure(rgb):
    return F.adaptive_avg_pool2d(rgb.clamp(0, 1), output_size=(ROWS, BANDS))


def luminance(rgb):
    weights = rgb.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
    return (rgb * weights).sum(dim=1, keepdim=True)


def stripe_image(measurement):
    upsampled = F.interpolate(measurement, size=(HEIGHT, BANDS), mode="bilinear", align_corners=False)
    rgb = upsampled[0].permute(1, 2, 0).cpu().numpy()
    band_width = round(WIDTH / BANDS)
    channel_widths = rgb * (255 * 0.087 * band_width / 60)
    white = channel_widths.min(axis=-1, keepdims=True)
    widths = np.concatenate((white, channel_widths - white), axis=-1)
    stops = np.cumsum(widths, axis=-1)[..., None]
    starts = stops - widths[..., None]
    x = np.arange(band_width)[None, None, None, :]
    coverage = np.maximum(0, np.minimum(x + 1, stops) - np.maximum(x, starts))
    palette = np.array([[255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]])
    pixels = np.rint(np.einsum("hbwx,wc->hbxc", coverage, palette)).astype(np.uint8)
    return Image.fromarray(pixels.reshape(HEIGHT, band_width * BANDS, 3)).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


@torch.no_grad()
def run(pipe, initial, conditions, target=None, strength=0.0, updates=UPDATE_STEPS, color_weight=1.0):
    scheduler = pipe.scheduler
    alphas = scheduler.alphas_cumprod.to(device=initial.device)
    latents = initial.clone()
    frames = {}
    residuals = []
    for index, (timestep, condition) in enumerate(zip(scheduler.timesteps, conditions, strict=True), start=1):
        step = int(timestep)
        alpha = alphas[step]
        eps = predict(pipe.unet, latents, timestep, condition).float()
        next_latents = scheduler.step(eps, timestep, latents.float(), eta=0., return_dict=False)[0]
        clean = (latents.float() - (1 - alpha).sqrt() * eps) / alpha.sqrt()

        if target is not None and index in updates:
            rgb = decode(pipe.vae, clean).clamp(0, 1)
            before = target - measure(rgb)
            weighted = luminance(before) * (1 - color_weight) + before * color_weight
            adjustment = F.interpolate(weighted, size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)
            proposed = (rgb + strength * adjustment).clamp(0, 1)
            old, new = pipe.vae.encode(torch.cat((rgb, proposed)) * 2 - 1).latent_dist.mode().chunk(2)
            delta_clean = (new - old) * pipe.vae.config.scaling_factor
            next_alpha = alphas[scheduler.timesteps[index]] if index < STEPS else scheduler.final_alpha_cumprod.to(alphas)
            next_latents = next_latents + next_alpha.sqrt() * delta_clean
            clean = clean + delta_clean
            residuals.append({"step": index, "error_before": before.abs().mean().item(),
                              "latent_edit_rms": delta_clean.square().mean().sqrt().item()})

        if index in FRAME_STEPS:
            frames[index] = to_image(decode(pipe.vae, clean))
        latents = next_latents.half()

    final = decode(pipe.vae, latents).clamp(0, 1)
    return final, frames, residuals


def compare_short_context(output, pipe, initial, conditions, gentle):
    target = torch.from_numpy(np.load(output / "shared-measurements.npy")).to(initial.device)
    tail = [conditions["neutral"]] * (STEPS - MEMORY_STEPS)
    label, strength, color_weight = ("gentle", 0.45, 0.18) if gentle else ("memory", MEMORY_STRENGTH, 1.0)
    measurements = {}
    for name, context in conditions.items():
        if gentle and name == "neutral":
            continue
        schedule = [context] * MEMORY_STEPS + tail
        final, frames, edits = run(pipe, initial, schedule, target, strength, MEMORY_UPDATES, color_weight)
        to_image(final).save(output / f"{label}-{name}.png")
        for index, frame in frames.items():
            frame.save(output / f"{label}-{name}-step-{index:02d}.png")
        delta = measure(final) - target
        error = delta.abs().mean().item()
        luma_error = luminance(delta).abs().mean().item()
        measurements[name] = dict(error=error, luma_error=luma_error, edits=edits)
        print(f"{label} {name}: RGB error {error:.4f}; luma error {luma_error:.4f}", flush=True)
    metadata = dict(seed=SEED, steps=STEPS, initial_steps=MEMORY_STEPS, final_prompt=NEUTRAL,
                    updates=MEMORY_UPDATES, strength=strength, color_weight=color_weight, measurements=measurements,
                    cuda_peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    (output / f"{label}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main(output, memory=False, gentle=False):
    output.mkdir(parents=True, exist_ok=True)
    pipe = model()
    conditions = text_conditions(pipe, memory)
    pipe.unet.to("cuda").eval()
    pipe.vae.to("cuda", dtype=torch.float32).eval()
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    initial = torch.randn((1, 4, HEIGHT // 8, WIDTH // 8), generator=torch.Generator().manual_seed(SEED))
    initial = initial.to(device="cuda", dtype=torch.float16)
    if memory:
        compare_short_context(output, pipe, initial, conditions, gentle)
        return

    controls = {}
    for name, condition in conditions.items():
        final, _, _ = run(pipe, initial, [condition] * STEPS)
        controls[name] = measure(final)
        to_image(final).save(output / f"{name}-control.png")
        print(f"Control {name}", flush=True)

    target = (controls["mona"] + controls["pearl"]) / 2
    np.save(output / "shared-measurements.npy", target.cpu().numpy())
    stripe_image(target).save(output / "shared.png")
    metrics = {}
    for name, condition in conditions.items():
        control_error = (controls[name] - target).abs().mean().item()
        metrics[name] = {"control_error": control_error, "strengths": {}}
        for strength in STRENGTHS:
            final, frames, residuals = run(pipe, initial, [condition] * STEPS, target, strength)
            tag = f"{name}-{round(strength * 100):02d}"
            to_image(final).save(output / f"{tag}.png")
            for index, frame in frames.items():
                frame.save(output / f"{tag}-step-{index:02d}.png")
            error = (measure(final) - target).abs().mean().item()
            metrics[name]["strengths"][str(strength)] = {"error": error, "edits": residuals}
            print(f"{tag}: {control_error:.4f} -> {error:.4f}", flush=True)

    settings = dict(model=MODEL, revision=REVISION, seed=SEED, size=[WIDTH, HEIGHT], steps=STEPS,
                    guidance=6.0, bands=BANDS, rows=ROWS, update_steps=UPDATE_STEPS,
                    strengths=STRENGTHS, prompts=PROMPTS, negative_prompts=NEGATIVES, metrics=metrics,
                    cuda_peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--gentle", action="store_true", help="Reduce chroma corrections in the short-context run.")
    args = parser.parse_args()
    main(args.output, args.memory or args.gentle, args.gentle)
