"""Use portrait color measurements to steer SDXL toward eight signal traces."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import numpy as np
import torch
from torch.nn import functional as F

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "40-stripe-completion"))
from recover import HEIGHT, MODEL, REVISION, STEPS, WIDTH, conditioning, decode, model, predict, to_image

sys.path.insert(0, str(EXPERIMENTS / "39-blind-layout"))
from sample import correct, far_view, tensor
from palette_projection import PALETTE, project

BANDS, ROWS, PITCH = 8, 126, WIDTH // 8
UPDATES = (8, 13, 18, 22, 25, 28, 30)
FLOOR = 0.018
PROMPT = ("eight narrow continuous vertical oscilloscope signal traces, parallel dark gaps, separate crisp white "
          "and saturated red green blue edges, subtle irregular changes in width, black background, abstract macro")
NEGATIVE = "letters, grid, labels, reflections, soft glow, visible facial features, frame"


def save(array, path):
    Image.fromarray(np.rint(array.clip(0, 1) * 255).astype(np.uint8)).save(path)


def budget_for(portrait, gain):
    reduced = np.asarray(portrait.resize((BANDS, ROWS), Image.Resampling.BOX), dtype=np.float32) / 255
    budget = FLOOR + gain * reduced
    target = torch.from_numpy(budget).permute(2, 0, 1)[None]
    rows = F.interpolate(target, (HEIGHT, BANDS), mode="bilinear", align_corners=False)
    return budget, rows[0].permute(1, 2, 0).numpy()


def rule(rows, wave):
    white = rows.min(axis=-1, keepdims=True)
    widths = PITCH * np.concatenate((white, rows - white), axis=-1)
    length = widths.sum(axis=-1)
    y = np.linspace(0, 2 * np.pi, HEIGHT)[:, None]
    lane = np.arange(BANDS)[None, :]
    wobble = (2.8 * np.sin(2.2 * y + 1.3 * lane) + 1.15 * np.sin(8.7 * y + 0.5 * lane)) if wave else 0
    front = (PITCH - length) / 2 + wobble
    ends = front[..., None] + widths.cumsum(axis=-1)
    starts = ends - widths
    x = np.arange(PITCH)
    mask = (np.minimum(x + 1, ends[..., None]) - np.maximum(x, starts[..., None])).clip(0)
    rgb = np.einsum("hbkx,kc->hbxc", mask, PALETTE)
    if np.max(np.abs(rgb.mean(axis=2) - rows)) > 1e-6:
        raise ValueError("A control line did not fit in its lane")
    return rgb.reshape(HEIGHT, WIDTH, 3)


@torch.no_grad()
def sample(pipe, text, noise, budget, rows, early, last, clean_gaps):
    times = pipe.scheduler.timesteps
    alphas = pipe.scheduler.alphas_cumprod.to(noise.device)
    state = noise * pipe.scheduler.init_noise_sigma
    observed = tensor(budget) if budget is not None else None
    goal = far_view(F.interpolate(observed, (HEIGHT, WIDTH), mode="bilinear",
                                  align_corners=False)) if observed is not None else None
    palette = noise.float().new_tensor([[0, 0, 0], *PALETTE.tolist()])
    previous = None
    records = []
    for index, step in enumerate(times, 1):
        result = pipe.scheduler.step(predict(pipe.unet, state, step, text).float(), step, state.float(), eta=0)
        state = result.prev_sample
        if observed is not None and index in UPDATES:
            clean = result.pred_original_sample
            prediction = decode(pipe.vae, clean).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            basis = prediction if previous is None else 0.72 * prediction + 0.28 * previous
            layout = {"center_radius": 14, "smoothing": 35} if clean_gaps else {}
            previous = project(basis, rows, **layout)
            pipe.unet.to("cpu")
            torch.cuda.empty_cache()
            final = index == STEPS
            adjusted = correct(pipe.vae, clean, observed, goal, tensor(previous), palette,
                               last if final else early, 0.065 if final else 0.075,
                               black_weight=2.0 if clean_gaps else 0)
            alpha = pipe.scheduler.final_alpha_cumprod.to(noise.device) if final else alphas[times[index]]
            state = state + alpha.sqrt() * (adjusted - clean)
            records.append(dict(step=index, latent_delta_rms=float((adjusted-clean).square().mean().sqrt())))
            pipe.unet.to("cuda")
        if index < STEPS:
            state = state.half()
    return decode(pipe.vae, state).clamp(0, 1), previous, records


@torch.no_grad()
def main(paths, output, gain, seed, rules_only, early, last, clean_gaps):
    output.mkdir(parents=True, exist_ok=True)
    sources = {}
    records = {}
    for path in paths:
        with Image.open(path) as im:
            p = im.convert("RGB")
        budget, rows = budget_for(p, gain)
        sources[path.stem] = budget, rows
        records[path.stem] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for name, curved in (("straight", False), ("wave", True)):
            save(rule(rows, curved), output / f"{path.stem}-{name}.png")
    if not rules_only:
        pipe = model()
        context = conditioning(pipe, PROMPT, NEGATIVE)
        context["time"][:] = context["time"].new_tensor([HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH])
        pipe.unet.to("cuda").eval().requires_grad_(False)
        pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
        pipe.vae.enable_gradient_checkpointing()
        pipe.scheduler.set_timesteps(STEPS, device="cuda")
        noise = torch.randn((1, 4, HEIGHT // 8, WIDTH // 8), dtype=torch.float16,
                            generator=torch.Generator().manual_seed(seed)).to("cuda")
        control, _, _ = sample(pipe, context, noise, None, None, early, last, clean_gaps)
        to_image(control).save(output / "unguided.png")
        for name, (budget, rows) in sources.items():
            result, proposal, edits = sample(pipe, context, noise, budget, rows, early, last, clean_gaps)
            to_image(result).save(output / f"{name}-sdxl.png")
            save(proposal, output / f"{name}-internal-proposal.png")
            error = (F.adaptive_avg_pool2d(result, (ROWS, BANDS)) - tensor(budget)).abs().mean().item()
            records[name].update(budget_mae=error, edits=edits)
            print(name, error, flush=True)
    metadata = dict(model=MODEL, revision=REVISION, bands=BANDS, samples_per_band=ROWS,
                    gain=gain, color_floor=FLOOR, seed=seed, size=[WIDTH, HEIGHT], steps=STEPS,
                    prompt=PROMPT, negative=NEGATIVE, early=early, last=last, update_steps=UPDATES,
                    rules_only=rules_only, clean_gaps=clean_gaps, sources=records)
    (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("portraits", type=Path, nargs="+")
    parser.add_argument("--gain", type=float, default=0.28)
    parser.add_argument("--seed", type=int, default=1942)
    parser.add_argument("--early", type=int, default=5)
    parser.add_argument("--last", type=int, default=27)
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--clean-gaps", action="store_true")
    args = parser.parse_args()
    if not 0 < args.gain < 0.65:
        parser.error("--gain must be between 0 and 0.65")
    main(args.portraits, args.output, args.gain, args.seed, args.rules_only, args.early, args.last, args.clean_gaps)
