"""Combine two SDXL text-conditioned predictions during every denoising update."""

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))

from PIL import Image
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "32-monalisa-zoom"))
from lora import attach
from render import MODEL, REVISION, conditioning, decode, encode, model, predict, rgb_tensor, to_image

W, H, STEPS = 672, 1008, 30
FAR = "Mona Lisa by Leonardo da Vinci, entire famous portrait including her folded hands and dark hair, masterpiece"
NEAR = {
    "eye": "A striking engraving of one large open human eye with a circular iris and two clean eyelids, screen printed with vertical white, bright red and green oscilloscope traces across pure black, one isolated eye, whole eye centered, very dark background, strong contrast, fine scratchboard details",
    "print": "One big upright fingerprint with a clean whorl and flowing thin white etched curving lines, large centered oval on solid black, pale cream red and green phosphor screen print, art made of clearly separated fine parallel signal traces",
}
NEGATIVE = "text, writing, borders, watermark, empty noise, illustration of a monitor, washed out color"


def ellipse_filter(shape, cutoff, device):
    h, w = shape
    horizontal = torch.fft.rfftfreq(w, device=device) * w
    vertical = torch.fft.fftfreq(h, device=device) * w
    rad2 = vertical[:, None].square() + horizontal[None, :].square()
    return torch.exp(-rad2 / (2 * cutoff**2))


def stripe_filter(shape, cutoff, device):
    h, w = shape
    horizontal = torch.fft.rfftfreq(w, device=device) * w
    vertical = torch.fft.fftfreq(h, device=device) * w
    bands = torch.tensor([12, 24, 36], device=device)
    horizontal_peaks = torch.exp(-0.5*((horizontal[:,None] - bands) / 1.65).square()).amax(dim=1)
    harmonic_energy = torch.exp(-0.5*(vertical[:, None] / 13).square()) * horizontal_peaks
    return torch.maximum(harmonic_energy, ellipse_filter(shape, cutoff, device))


def low_pass(tensor, mask):
    return torch.fft.irfft2(torch.fft.rfft2(tensor.float()) * mask, s=tensor.shape[-2:])


def get_condition(pipe, prompt):
    condition = conditioning(pipe, prompt, NEGATIVE)
    condition["time"][:] = condition["time"].new_tensor([H, W, 0, 0, H, W])
    return condition


@torch.no_grad()
def run(pipe, start, conditions, kind, cutoff, high_gain, reference=None, anchor=0.0, anchor_mode="radial"):
    schedule = pipe.scheduler
    mask = ellipse_filter(start.shape[-2:], cutoff, start.device)
    reference_mask = stripe_filter(start.shape[-2:], cutoff, start.device) if anchor_mode == "stripes" else mask
    noise = start.clone()
    for index, tick in enumerate(schedule.timesteps):
        if kind != "near":
            pipe.unet.enable_adapters()
            low = predict(pipe.unet, noise, tick, conditions["far"]).float()
        if kind != "far":
            pipe.unet.disable_adapters()
            high = predict(pipe.unet, noise, tick, conditions["near"]).float()
        if kind == "far":
            epsilon = low
        elif kind == "near":
            epsilon = high
        else:
            epsilon = low_pass(low, mask) + high_gain * (high - low_pass(high, mask))
        update = schedule.step(epsilon, tick, noise.float(), eta=0)
        state = update.prev_sample
        if reference is not None and anchor and kind == "joint":
            remaining_alpha = (schedule.alphas_cumprod[schedule.timesteps[index + 1]]
                               if index + 1 < len(schedule.timesteps) else schedule.final_alpha_cumprod)
            difference = low_pass(reference - update.pred_original_sample, reference_mask)
            state = state + anchor * remaining_alpha.sqrt().to(state.device) * difference
        noise = state.half() if index + 1 < len(schedule.timesteps) else state
    return to_image(decode(pipe.vae, noise))


def main(weights, reference, output, names, seeds, cutoffs, anchor, high_gain, controls, anchor_mode):
    output.mkdir(parents=True, exist_ok=True)
    pipe = model()
    attach(pipe.unet)
    state = set_peft_model_state_dict(pipe.unet, load_file(weights), adapter_name="default")
    if state.unexpected_keys:
        raise ValueError(f"Unexpected LoRA keys in {weights}")
    far = get_condition(pipe, FAR)
    conditions = {name: dict(far=far, near=get_condition(pipe, NEAR[name])) for name in names}
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    with torch.no_grad():
        guide = None
        if anchor:
            with Image.open(reference) as image:
                pixels = image.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
            guide = encode(pipe, rgb_tensor(pixels))
    records = []
    for seed in seeds:
        start = torch.randn((1, 4, H // 8, W // 8), generator=torch.Generator().manual_seed(seed))
        start = start.to(device="cuda", dtype=torch.float16)
        for name in names:
            jobs = [("joint", cutoff) for cutoff in cutoffs]
            if controls:
                jobs += [("near", cutoffs[0]), ("far", cutoffs[0])]
            for kind, cutoff in jobs:
                art = run(pipe, start, conditions[name], kind, cutoff, high_gain, guide, anchor, anchor_mode)
                filename = (f"{name}-{seed}-{kind}-f{cutoff:g}.png" if kind == "joint"
                            else f"{name}-{seed}-{kind}.png")
                art.save(output / filename)
                records.append(dict(file=filename, seed=seed, kind=kind, motif=name, cutoff=cutoff))
                print(filename, flush=True)
    configuration = dict(model=MODEL, revision=REVISION, adapter=weights.name, dims=[W,H], steps=STEPS,
                         far=FAR, near=NEAR, negative=NEGATIVE, reference=reference.name, anchor=anchor,
                         anchor_mode=anchor_mode, high_gain=high_gain, outputs=records,
                         peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    (output / "settings.json").write_text(json.dumps(configuration, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--names", nargs="+", choices=tuple(NEAR), default=list(NEAR))
    parser.add_argument("--seeds", nargs="+", type=int, default=[391])
    parser.add_argument("--cutoffs", nargs="+", type=float, default=[8, 15, 23])
    parser.add_argument("--anchor", type=float, default=0)
    parser.add_argument("--anchor-mode", choices=["radial", "stripes"], default="radial")
    parser.add_argument("--high-gain", type=float, default=1)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    main(args.weights, args.reference, args.output, args.names, args.seeds, args.cutoffs,
         args.anchor, args.high_gain, args.controls, args.anchor_mode)
