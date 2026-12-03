"""Guide SDXL clean predictions toward sparse, connected RGB palette regions."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F


PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/32-monalisa-zoom"))
from render import MODEL, REVISION, conditioning, decode, encode, model, predict, rgb_tensor, to_image
from palette_projection import project

from PIL import Image


WIDTH, HEIGHT, BANDS, ROWS = 672, 1008, 12, 126
STEPS, PASSES, SEED = 32, 16, 2048
REFINE_STEPS = (10, 14, 16)
PROMPT = "Thin isolated analog electrical signal traces, crisp white red green and blue bands on black, vertical phosphor readout"
NEGATIVE = "faces, hands, painting, portrait, glass reflections, gradients, blurry colors, glow, letters, watermark, panel border"


def measure(rgb):
    return F.adaptive_avg_pool2d(rgb, (ROWS, BANDS))


def display_measure(rgb):
    small = F.interpolate(rgb, size=(120, 80), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    padded = F.pad(small, (1, 1, 0, 0), mode="replicate")
    return 0.2 * padded[..., :-2] + 0.6 * small + 0.2 * padded[..., 2:]


def align_band_centers(rgb, reference):
    """Move each starting trace toward the reference without borrowing its colors."""
    pitch = WIDTH // BANDS
    columns = torch.arange(pitch, device=rgb.device, dtype=rgb.dtype)

    def centers(image):
        power = image.amax(dim=1).reshape(1, HEIGHT, BANDS, pitch).square()
        mass = power.sum(dim=-1)
        return (power * columns).sum(dim=-1) / mass.clamp_min(0.1), mass

    start, start_mass = centers(rgb)
    target, target_mass = centers(reference)
    reliable = (start_mass > 0.1) & (target_mass > 0.1)
    offsets = torch.where(reliable, target - start, 0).transpose(1, 2)
    offsets = F.avg_pool1d(F.pad(offsets, (6, 6), mode="replicate"), 13, stride=1)
    start = start.clamp(1, pitch - 2)
    target = (start + offsets.transpose(1, 2)).clamp(1, pitch - 2)
    left = columns * (start / target)[..., None]
    right = (pitch - 1) - (pitch - 1 - columns) * ((pitch - 1 - start) / (pitch - 1 - target))[..., None]
    x = torch.where(columns <= target[..., None], left, right)
    x = (x + (torch.arange(BANDS, device=rgb.device) * pitch)[:, None]).reshape(1, HEIGHT, WIDTH)
    y = torch.linspace(-1, 1, HEIGHT, device=rgb.device, dtype=rgb.dtype)[None, :, None].expand_as(x)
    grid = torch.stack((2 * x / (WIDTH - 1) - 1, y), dim=-1)
    return F.grid_sample(rgb, grid, padding_mode="border", align_corners=True)


def palette_distances(rgb, palette):
    dot = torch.einsum("bchw,kc->bkhw", rgb, palette)
    return (rgb.square().sum(dim=1, keepdim=True) - 2 * dot + palette.square().sum(dim=1)[None, :, None, None]).clamp_min(0)


def target_distribution(target):
    white = target.amin(dim=1, keepdim=True)
    colors = torch.cat((white, target - white), dim=1)
    return torch.cat((1 - colors.sum(dim=1, keepdim=True), colors), dim=1)


def compactness(assignments):
    membership = assignments[:, 1:].reshape(1, 4, HEIGHT, BANDS, WIDTH//BANDS)
    coordinate = torch.linspace(-1, 1, WIDTH//BANDS, device=assignments.device)
    mass = membership.mean(dim=-1)
    centroid = (membership * coordinate).mean(dim=-1)
    variance = (membership * coordinate.square()).mean(dim=-1) - centroid.square() / (mass + 1e-6)
    vertical = (assignments[:, :, 2:] - assignments[:, :, :-2]).abs().mean()
    return variance.mean() + vertical


def correct(vae, clean, target, histogram, palette, grouped, proposal=None, display=None, proposal_weight=4):
    with torch.enable_grad():
        latent = clean.detach().float().clone().requires_grad_(True)
        objective = torch.optim.Adam([latent], lr=0.075)
        for _ in range(6 if proposal is not None else 4):
            objective.zero_grad(set_to_none=True)
            rgb = decode(vae, latent).clamp(0, 1)
            dist = palette_distances(rgb, palette)
            probabilities = (-dist / 0.055).softmax(dim=1)
            color = (dist.amin(dim=1, keepdim=True) * (0.3 + rgb.detach().amax(dim=1, keepdim=True))).mean()
            measurement = F.mse_loss(measure(rgb), target)
            distribution = F.mse_loss(measure(probabilities), histogram)
            loss = 14 * measurement + 0.8 * color + 3 * distribution
            if grouped:
                loss = loss + 0.8 * compactness(probabilities)
            if proposal is not None:
                loss = loss + proposal_weight * F.mse_loss(rgb, proposal)
            if display is not None:
                target_display, weight = display
                loss = loss + weight * F.mse_loss(display_measure(rgb), target_display)
            loss.backward()
            if not torch.isfinite(latent.grad).all():
                raise RuntimeError("Nonfinite palette gradient")
            objective.step()
        return latent.detach()


def assign_bands(rgb, target_rows):
    predicted = rgb[0].permute(1,2,0).float().cpu().numpy()
    return project(predicted, target_rows)


@torch.no_grad()
def generate(pipe, initial, condition, timesteps, target, palette, mode, target_rows, display, anchor, proposal_weight):
    scheduler = pipe.scheduler
    alphas = scheduler.alphas_cumprod.to(initial.device)
    histogram = target_distribution(target)
    state = initial.clone()
    edits = []
    for index, timestep in enumerate(timesteps, start=1):
        eps = predict(pipe.unet, state, timestep, condition).float()
        step = scheduler.step(eps, timestep, state.float(), eta=0)
        state = step.prev_sample
        if mode != "control" and index in REFINE_STEPS:
            clean = step.pred_original_sample
            proposal = None
            if mode == "connected":
                preview = decode(pipe.vae, clean).clamp(0, 1)
                if anchor is not None:
                    reference, weight = anchor
                    preview = preview.lerp(reference, weight)
                raster = assign_bands(preview, target_rows)
                proposal = torch.from_numpy(raster).permute(2,0,1)[None].to(clean.device)
            pipe.unet.to("cpu")
            torch.cuda.empty_cache()
            corrected = correct(pipe.vae, clean, target, histogram, palette, mode != "palette", proposal, display,
                                proposal_weight)
            pipe.unet.to(initial.device)
            next_alpha = alphas[timesteps[index]] if index < len(timesteps) else scheduler.final_alpha_cumprod.to(alphas)
            delta = corrected - clean
            if not bool(delta.abs().max() > 0):
                raise RuntimeError("Palette guidance produced no latent update")
            state = state + next_alpha.sqrt() * delta
            edits.append(dict(step=index, latent_delta_rms=delta.square().mean().sqrt().item()))
        state = state.half() if index < len(timesteps) else state
    return decode(pipe.vae, state).clamp(0, 1), edits


def main(reference, start, output, seed, modes, display_weight, anchor_weight, proposal_weight, align_start):
    output.mkdir(parents=True, exist_ok=True)
    pipe = model()
    condition = conditioning(pipe, PROMPT, NEGATIVE)
    condition["time"][:] = condition["time"].new_tensor([HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH])
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    timesteps = pipe.scheduler.timesteps[-PASSES:]

    with Image.open(reference) as im:
        reference_rgb = rgb_tensor(im.convert("RGB"))
        target = measure(reference_rgb)
        target_display = display_measure(reference_rgb)
        display = (target_display, display_weight) if display_weight else None
        anchor = None
        if anchor_weight or align_start:
            reference_at_output_size = F.interpolate(reference_rgb, size=(HEIGHT, WIDTH), mode="bilinear",
                                                     align_corners=False, antialias=True)
        if anchor_weight:
            anchor = (reference_at_output_size, anchor_weight)
        row_values = F.adaptive_avg_pool2d(reference_rgb, (HEIGHT, BANDS))
        target_rows = row_values[0].permute(1,2,0).cpu().numpy()
    with Image.open(start) as im:
        rgb = rgb_tensor(im.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))
    with torch.no_grad():
        if align_start:
            rgb = align_band_centers(rgb, reference_at_output_size)
        latent = encode(pipe, rgb)
        noise = torch.randn(latent.size(), generator=torch.Generator().manual_seed(seed)).to("cuda")
        initial = pipe.scheduler.add_noise(latent, noise, timesteps[:1]).half()
    palette = target.new_tensor([[0,0,0], [1,1,1], [1,0,0], [0,1,0], [0,0,1]])
    records = {}
    for mode in modes:
        final, edits = generate(pipe, initial, condition, timesteps, target, palette, mode, target_rows, display,
                                anchor, proposal_weight)
        to_image(final).save(output / f"{mode}.png")
        if mode == "connected":
            raster = assign_bands(final, target_rows)
            Image.fromarray(np.rint(raster * 255).astype(np.uint8)).save(output / "connected-palette.png")
        nearest = palette_distances(final, palette[1:]).amin(dim=1)
        active = final.amax(dim=1) > (31/255)
        records[mode] = dict(rgb_mae=(measure(final)-target).abs().mean().item(),
                             display_mae=(display_measure(final)-target_display).abs().mean().item(),
                             visible=active.float().mean().item(),
                             primary_fraction=(nearest[active] < 0.09).float().mean().item(), edits=edits)
        print(mode, records[mode], flush=True)
    settings = dict(model=MODEL, revision=REVISION, seed=seed, reference=reference.name, start=start.name,
                    dimensions=[WIDTH,HEIGHT], steps=STEPS, passes=PASSES, prompt=PROMPT, negative=NEGATIVE,
                    palette=palette.tolist(), loss_steps=REFINE_STEPS, display_weight=display_weight,
                    anchor_weight=anchor_weight, proposal_weight=proposal_weight, align_start=align_start,
                    records=records,
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (output/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("reference",type=Path)
    parser.add_argument("start",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--display-weight",type=float,default=0.0)
    parser.add_argument("--anchor-weight",type=float,default=0.0)
    parser.add_argument("--proposal-weight",type=float,default=4.0)
    parser.add_argument("--align-start",action="store_true")
    parser.add_argument("--modes", choices=("control", "palette", "grouped", "connected"), nargs="+",
                        default=("control", "palette", "grouped"))
    args=parser.parse_args()
    if not 0 <= args.anchor_weight <= 1:
        parser.error("--anchor-weight must be between 0 and 1")
    main(args.reference,args.start,args.output,args.seed,args.modes,args.display_weight,args.anchor_weight,
         args.proposal_weight,args.align_start)
