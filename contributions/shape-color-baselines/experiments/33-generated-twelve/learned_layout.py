"""Hold coarse portrait color while taking the fine layout from SDXL."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/32-monalisa-zoom"))
from render import Apertures, HEIGHT, WIDTH, MODEL, REVISION, conditioning, decode, denoise, encode, model, predict, rgb_tensor, to_image

from PIL import Image


COUNT = 12
ROWS = 120
STEPS = 32
SEED = 2048
NEGATIVE = "face, human, portrait, lettering, horizontal grid, painting, panel, border, photograph of an object"
PROMPTS = {
    "phosphor": (
        "Minimal analog RGB oscilloscope, sparsely spaced vertical neon electrical wave traces, black negative space, "
        "separate very fine colored curves with jitter and bends, red green white and blue phosphor, "
        "abstract scientific readout, no text, thin isolated vertical signals only"
    ),
    "filament": (
        "Very thin vertical glass threads on pure black, macro view of sparse fiber optic filaments, "
        "small brilliant sparks travel along irregular vertical threads, separated graceful strands, "
        "spectral colored reflections on black, abstract light photography, no text"
    ),
}


class GeneratedLayout(Apertures):
    def __init__(self, fine_view, continuous, support_columns, target_gain):
        self.shape = (ROWS, COUNT)
        self.target_gain = target_gain
        pitch = 54
        luma = fine_view.amax(dim=1, keepdim=True)
        luma = F.avg_pool2d(luma, (15, 3), stride=1, padding=(7, 1), count_include_pad=False)
        ordered = F.interpolate(luma, size=(HEIGHT, COUNT * pitch), mode="bilinear", align_corners=False)
        tiles = ordered.reshape(1, 1, HEIGHT, COUNT, pitch)
        if continuous:
            column = torch.arange(pitch, device=tiles.device, dtype=tiles.dtype)
            centers = ((tiles * 12).softmax(dim=-1) * column).sum(dim=-1)
            centers = F.avg_pool2d(centers, (53, 1), stride=1, padding=(26, 0), count_include_pad=False)
            distance = (column - centers.clamp(10, pitch - 11)[..., None]).abs()
            corridors = ((support_columns / 2 + 0.75 - distance) / 1.5).clamp(0, 1)
        else:
            indices = tiles.topk(support_columns, dim=-1).indices
            corridors = torch.zeros_like(tiles).scatter_(-1, indices, 1)
        corridors = corridors.reshape(1, 1, HEIGHT, COUNT * pitch)
        self.openings = F.interpolate(corridors, size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)
        self.openings = F.avg_pool2d(self.openings, (7, 3), stride=1, padding=(3, 1), count_include_pad=False)
        self.fill = self.measure(self.openings)

    def target(self, anchor):
        return self.measure(anchor) * self.target_gain


@torch.no_grad()
def create_fine_view(pipe, start, condition):
    latent = start
    for step in pipe.scheduler.timesteps:
        noise = predict(pipe.unet, latent, step, condition).float()
        latent = pipe.scheduler.step(noise, step, latent.float(), eta=0, return_dict=False)[0].half()
    return decode(pipe.vae, latent).clamp(0, 1), latent


def source_noise(seed):
    return torch.randn((1, 4, HEIGHT // 8, WIDTH // 8), generator=torch.Generator().manual_seed(seed)).to("cuda")


def main(source, output, seed, continuous, support_columns, target_gain, priors):
    output.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        portrait = rgb_tensor(image.convert("RGB"))
    pipe = model()
    conditions = {name: conditioning(pipe, prompt, NEGATIVE) for name, prompt in PROMPTS.items()}
    pipe.unet.to("cuda").eval()
    pipe.vae.to("cuda", dtype=torch.float32).eval()
    pipe.vae.enable_slicing()
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    suffix = pipe.scheduler.timesteps[-20:]
    start = source_noise(seed).half()
    continuation = source_noise(seed + 1)
    records = {}

    for name, condition in conditions.items():
        if priors is None:
            prior, latent = create_fine_view(pipe, start, condition)
        else:
            with Image.open(priors / f"{name}-prior.png") as image:
                prior = rgb_tensor(image.convert("RGB"))
            with torch.no_grad():
                latent = encode(pipe, prior).half()
        to_image(prior).save(output / f"{name}-prior.png")
        layout = GeneratedLayout(prior, continuous, support_columns, target_gain)
        to_image(layout.openings.expand(1, 3, HEIGHT, WIDTH)).save(output / f"{name}-support.png")
        target = layout.target((portrait * 1.1).clamp(0, 1))
        noisy = pipe.scheduler.add_noise(latent, continuation, suffix[:1]).half()
        final, edits = denoise(pipe, condition, noisy, suffix, target, 0.86, 80, (3, 6, 9, 12, 15, 18, 19), layout)
        to_image(final).save(output / f"{name}.png")
        before = (layout.measure(prior) - target).abs().mean().item()
        after = (layout.measure(final) - target).abs().mean().item()
        support_amount = layout.openings.mean().item()
        records[name] = dict(prior_error=before, final_error=after, mean_support=support_amount, latent_edits=edits)
        print(f"{name}: {before:.4f} -> {after:.4f}; support {support_amount:.3f}", flush=True)

    metadata = dict(model=MODEL, revision=REVISION, source=source.name, seed=seed, bands=COUNT, rows=ROWS, continuous=continuous,
                    steps=STEPS, continuation_steps=len(suffix), prompts=PROMPTS, negative=NEGATIVE,
                    support_columns=support_columns, target_gain=target_gain,
                    priors_dir=priors.name if priors else None, records=records,
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (output / "settings.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--support-columns", type=int, default=14)
    parser.add_argument("--target-gain", type=float, default=14/54)
    parser.add_argument("--priors", type=Path)
    args = parser.parse_args()
    if not 1 <= args.support_columns <= 20 or not 0 < args.target_gain <= .4:
        parser.error("Expected 1–20 support columns and a target gain in (0, 0.4]")
    main(args.source, args.output, args.seed, args.continuous, args.support_columns, args.target_gain, args.priors)
