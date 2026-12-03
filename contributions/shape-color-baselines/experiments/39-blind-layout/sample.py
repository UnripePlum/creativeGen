"""Generate 12-strand layouts from noise with measurements imposed inside DDIM."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from protocol import BANDS, EXPERIMENTS, HEIGHT, PITCH, WIDTH, expand, save
from palette_projection import project

sys.path.insert(0, str(EXPERIMENTS / "34-palette"))
sys.path.insert(0, str(EXPERIMENTS / "37-signal-adapter"))
from render import MODEL, REVISION, conditioning, decode, model, predict, to_image
from lora import attach
from train import load_adapter
from palette_diffusion import compactness, palette_distances, target_distribution

STEPS = 30
CORRECTIONS = (9, 15, 21, 25, 28, 30)
DIRECT_CORRECTIONS = (7, 11, 15, 19, 23, 26, 28, 29)
TRACE_STEPS = (7, 15, 23, 29, 30)
PROMPT = ("A sparse portrait of Mona Lisa by Leonardo da Vinci transmitted as twelve narrow white red green "
          "and blue electrical waves, solid black background")
NEGATIVE = "picture frame, letters, a monitor, mixed pastel colors, glow, visible eyes or skin between the traces"


def pool(rgb, rows, bands=BANDS):
    return F.adaptive_avg_pool2d(rgb, (rows, bands))


def far_view(rgb):
    """Measure the broad portrait signal without prescribing its within-lane phase."""
    reduced = F.interpolate(rgb, (60, 40), mode="bilinear", align_corners=False, antialias=True)
    smoothed = F.avg_pool2d(reduced, 5, stride=1, padding=2, count_include_pad=False)
    return smoothed


def correct(vae, clean, target, goal, projected, palette, iterations, rate, black_weight=0.0):
    with torch.enable_grad():
        latent = clean.detach().clone().float().requires_grad_(True)
        optimizer = torch.optim.Adam([latent], lr=rate)
        for _ in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            rgb = decode(vae, latent)
            residual = rgb - projected
            derivative = residual[..., 1:] - residual[..., :-1]
            color = palette_distances(rgb, palette).amin(dim=1).mean()
            budget = F.l1_loss(pool(rgb, *target.shape[-2:]), target)
            first = F.l1_loss(far_view(rgb), goal)
            loss = residual.abs().mean() + 2 * residual.square().mean() + 0.28 * derivative.abs().mean()
            loss = loss + 1.25 * budget + 1.6 * first + 0.3 * color
            if black_weight:
                empty = projected.amax(dim=1, keepdim=True) < 0.01
                loss = loss + black_weight * (rgb.clamp_min(0) * empty).mean()
            loss.backward()
            if not torch.isfinite(latent.grad).all():
                raise FloatingPointError("Nonfinite DDIM correction")
            optimizer.step()
    return latent.detach()


def grouped_color_loss(membership, target):
    """Keep white and RGB ordered around a free center, without drawing that center."""
    groups = membership[:, 1:].reshape(1, 4, HEIGHT, BANDS, PITCH)
    fraction = F.interpolate(target[:, 1:], (HEIGHT, BANDS), mode="bilinear", align_corners=False)
    relative = fraction.cumsum(dim=1) - 0.5 * fraction
    x = torch.linspace(0, 1, PITCH, device=groups.device)
    mass = groups.mean(dim=-1)
    location = (groups * x).mean(dim=-1) / mass.clamp_min(1e-4)
    origin = ((location - relative) * fraction).sum(dim=1, keepdim=True)
    origin = origin / fraction.sum(dim=1, keepdim=True).clamp_min(1e-4)
    arrangement = ((location - relative - origin).abs() * fraction).mean()
    variance = (groups * (x - location[..., None]).square()).mean(dim=-1)
    excess = (variance - mass * fraction.square() / 12).clamp_min(0).mean()
    movement = origin[:, :, 2:] - origin[:, :, :-2]
    return 6 * arrangement + 18 * excess + 0.3 * movement.abs().mean()


def correct_direct(vae, clean, target, goal, palette, iterations, rate, mode):
    """Steer the latent using color totals and soft penalties without any target raster."""
    with torch.enable_grad():
        latent = clean.detach().clone().float().requires_grad_(True)
        optimizer = torch.optim.Adam([latent], lr=rate)
        histogram = target_distribution(target)
        column = torch.arange(PITCH, device=clean.device)
        seam = (1 - torch.minimum(column, PITCH - 1 - column) / 6).clamp_min(0)
        for _ in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            rgb = decode(vae, latent).clamp(0, 1)
            distances = palette_distances(rgb, palette)
            membership = (-distances / 0.085).softmax(dim=1)
            measurement = pool(rgb, target.shape[-2])
            distribution = pool(membership, target.shape[-2])
            loss = 7 * F.smooth_l1_loss(measurement, target, beta=0.045)
            loss = loss + 2 * F.smooth_l1_loss(distribution, histogram, beta=0.045)
            loss = loss + 2.5 * F.smooth_l1_loss(far_view(rgb), goal, beta=0.04)
            nearest = distances.amin(dim=1)
            loss = loss + 1.2 * nearest.mean() + 0.85 * compactness(membership)
            loss = loss + (rgb.reshape(1, 3, HEIGHT, BANDS, PITCH) * seam).mean()
            if mode in ("refined", "ordered"):
                edge = rgb[..., 1:] - rgb[..., :-1]
                vertical = rgb[..., 2:, :] - rgb[..., :-2, :]
                intensity = rgb.amax(dim=1).reshape(1, HEIGHT, BANDS, PITCH)
                window = torch.linspace(-1, 1, PITCH, device=rgb.device)
                mass = intensity.mean(dim=-1)
                center = (intensity * window).mean(dim=-1) / (mass + 0.01)
                spread = (intensity * (window - center[..., None]).square()).mean()
                loss = loss + 0.5 * (nearest + 0.0025).sqrt().mean() + 0.8 * spread
                loss = loss + 0.3 * edge.abs().mean() + 0.24 * vertical.abs().mean()
            if mode == "ordered":
                loss = loss + grouped_color_loss(membership, histogram)
            loss.backward()
            if not torch.isfinite(latent.grad).all():
                raise FloatingPointError("Nonfinite palette-only correction")
            optimizer.step()
    return latent.detach()


def tensor(array, device="cuda"):
    return torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).permute(2, 0, 1)[None].to(device)


@torch.no_grad()
def sample(pipe, context, seed, target_rows, budget, goal, mode, early, last, trace=None, trace_all=False):
    shape = (1, 4, HEIGHT // 8, WIDTH // 8)
    noise = torch.randn(shape, dtype=torch.float16, generator=torch.Generator().manual_seed(seed))
    state = noise.to("cuda") * pipe.scheduler.init_noise_sigma
    palette = budget.new_tensor([[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    timesteps = pipe.scheduler.timesteps
    alphas = pipe.scheduler.alphas_cumprod.to(state.device)
    previous = None
    records = []
    correction_steps = CORRECTIONS if mode == "guided" else () if mode == "unguided" else DIRECT_CORRECTIONS
    if trace_all:
        to_image(decode(pipe.vae, state)).save(trace / "state-00.png")
    for index, timestep in enumerate(timesteps, start=1):
        predicted_noise = predict(pipe.unet, state, timestep, context).float()
        result = pipe.scheduler.step(predicted_noise, timestep, state.float(), eta=0)
        state = result.prev_sample
        if trace is not None and (trace_all or index in TRACE_STEPS):
            to_image(decode(pipe.vae, result.pred_original_sample)).save(trace / f"step-{index:02d}.png")
        if index in correction_steps:
            clean = result.pred_original_sample
            pipe.unet.to("cpu")
            torch.cuda.empty_cache()
            final_step = index == STEPS
            if mode != "guided":
                adapted = correct_direct(pipe.vae, clean, budget, goal, palette,
                                         last if index == DIRECT_CORRECTIONS[-1] else early,
                                         0.061, mode)
            else:
                raw = decode(pipe.vae, clean).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                basis = raw if previous is None else 0.78 * raw + 0.22 * previous
                previous = project(basis, target_rows)
                adapted = correct(pipe.vae, clean, budget, goal, tensor(previous), palette,
                                  last if final_step else early, 0.065 if final_step else 0.082)
            pipe.unet.to("cuda")
            next_alpha = pipe.scheduler.final_alpha_cumprod.to(state.device) if final_step else alphas[timesteps[index]]
            delta = adapted - clean
            state = state + next_alpha.sqrt() * delta
            records.append(dict(step=index, latent_delta_rms=float(delta.square().mean().sqrt())))
            print(seed, records[-1], flush=True)
        if index < STEPS:
            state = state.half()
        if trace_all:
            to_image(decode(pipe.vae, state)).save(trace / f"state-{index:02d}.png")
    return decode(pipe.vae, state).clamp(0, 1), previous, records


def main(budget_path, adapter, output, seeds, modes, early, last, save_trace, trace_all):
    output.mkdir(parents=True, exist_ok=True)
    reduced = np.load(budget_path, allow_pickle=False)
    target_rows = expand(reduced)
    budget = tensor(reduced)
    goal = far_view(F.interpolate(budget, (HEIGHT, WIDTH), mode="bilinear", align_corners=False))
    pipe = model()
    attach(pipe.unet)
    load_adapter(pipe.unet, adapter)
    context = conditioning(pipe, PROMPT, NEGATIVE)
    context["time"][:] = context["time"].new_tensor([HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH])
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    results = {}
    for seed in seeds:
        for mode in modes:
            stem = f"{seed}-{mode}"
            trace = output / stem if save_trace or trace_all else None
            if trace is not None:
                trace.mkdir(exist_ok=True)
            raw, proposal, records = sample(pipe, context, seed, target_rows, budget, goal, mode, early, last,
                                             trace, trace_all)
            to_image(raw).save(output / f"{stem}.png")
            if proposal is not None:
                save(proposal, output / f"{stem}-internal-target.png")
            results[stem] = dict(edits=records, budget_mae=float((pool(raw, reduced.shape[0])-budget).abs().mean()),
                                 far_mae=float((far_view(raw)-goal).abs().mean()))
            print(stem, results[stem], flush=True)
    (output / "settings.json").write_text(json.dumps(dict(
        model=MODEL, revision=REVISION, adapter=str(adapter), input=str(budget_path), prompt=PROMPT,
        negative=NEGATIVE, steps=STEPS, corrections=CORRECTIONS, direct_corrections=DIRECT_CORRECTIONS,
        early=early, last=last,
        trace_steps=list(range(1, STEPS + 1)) if trace_all else TRACE_STEPS if save_trace else (),
        state_trace_steps=list(range(STEPS + 1)) if trace_all else (),
        results=results, peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[391, 807, 94])
    parser.add_argument("--modes", nargs="+", choices=("unguided", "guided", "direct", "refined", "ordered"),
                        default=["unguided", "guided"])
    parser.add_argument("--early", type=int, default=5)
    parser.add_argument("--last", type=int, default=20)
    parser.add_argument("--trace", action="store_true", help="Save the clean prediction before corrections at five steps")
    parser.add_argument("--trace-all", action="store_true", help="Save every clean prediction and noisy state")
    args = parser.parse_args()
    main(args.budget, args.adapter, args.output, args.seeds, args.modes, args.early, args.last,
         args.trace, args.trace_all)
