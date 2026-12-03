"""Estimate SDXL caption compatibility on the exact raster views used by CLIP."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from recognize import read, view
from recover import MODEL, REVISION, encode, model, rgb_tensor

SIZE = 512
TIMES = (250, 400, 550, 700)
SEEDS = (17, 81, 94, 101, 180, 218, 271, 318)
SUBJECTS = ("the Mona Lisa", "thin vertical colored stripes")
TEMPLATES = ("An image showing {}.", "An artwork depicting {}.")


def displaced_stripes(source):
    """Break the global portrait while retaining the original per-column waveform pixels."""
    rgb = np.array(source)
    lane = source.width // 12
    if 12 * lane != source.width:
        raise ValueError("Expected twelve evenly divided lanes")
    offsets = (233, 411, 129, 711, 478, 877, 146, 694, 389, 513, 702, 294)
    for index, offset in enumerate(offsets):
        columns = slice(lane * index, lane * (index + 1))
        rgb[:, columns] = np.roll(rgb[:, columns], shift=offset, axis=0)
    return Image.fromarray(rgb)


def bounds(width, mode, ratio, side):
    if mode == "canvas":
        fraction = width / 960
        horizontal, vertical = fraction, fraction * ratio
    else:
        horizontal, vertical = min(1, 1 / ratio), min(1, ratio)
    x = slice(math.floor(side * (1 - horizontal) / 2), math.ceil(side * (1 + horizontal) / 2))
    y = slice(math.floor(side * (1 - vertical) / 2), math.ceil(side * (1 + vertical) / 2))
    return y, x


def summarize(records, scope):
    scores = np.array([row[scope] for row in records]).reshape(len(SEEDS), len(TIMES), len(TEMPLATES), 2)
    gap = scores[..., 1] - scores[..., 0]
    seed_gap = gap.mean(axis=(1, 2))
    return dict(gap=float(gap.mean()), positive_seeds=int((seed_gap > 0).sum()),
                gap_by_timestep=gap.mean(axis=(0, 2)).tolist(),
                gap_by_template=gap.mean(axis=(0, 1)).tolist(),
                mean_error=scores.mean(axis=(0, 1, 2)).tolist())


@torch.inference_mode()
def main(source, anchor, output):
    output.mkdir(parents=True, exist_ok=True)
    artwork = read(source)
    clean = read(anchor)
    shuffled = displaced_stripes(artwork)
    shuffled.save(output / "shifted-lines.png")
    cases = [(name, width, mode, image)
             for name, image, modes in (
                 ("stripes", artwork, ("canvas", "isolated")),
                 ("clean-portrait", clean, ("canvas",)),
                 ("shifted-lines", shuffled, ("canvas",)),
             ) for mode in modes for width in (80, 480)]
    pipe = model()
    if pipe.scheduler.config.prediction_type != "epsilon":
        raise ValueError("This comparison expects SDXL epsilon prediction")
    captions = [template.format(subject) for template in TEMPLATES for subject in SUBJECTS]
    pipe.text_encoder.to("cuda").eval()
    pipe.text_encoder_2.to("cuda").eval()
    tokens, _, pooled, _ = pipe.encode_prompt(captions, device="cuda", do_classifier_free_guidance=False)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    pipe.unet.to("cuda").eval()
    pipe.vae.to("cuda", dtype=torch.float32).eval()
    time_ids = tokens.new_tensor([[SIZE, SIZE, 0, 0, SIZE, SIZE]] * len(captions))
    reports = {}

    for name, width, mode, source_image in cases:
        key = f"{name}-{mode}-{width}"
        rendered = view(source_image, width, mode)
        rendered.save(output / f"{key}.png")
        model_view = rendered.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
        latent = encode(pipe, rgb_tensor(model_view)).float()
        y, x = bounds(width, mode, source_image.height / source_image.width, latent.shape[-1])
        records = []
        for seed in SEEDS:
            noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(seed)).to("cuda")
            for step in TIMES:
                t = torch.tensor([step], device="cuda")
                noisy = pipe.scheduler.add_noise(latent, noise, t).half().repeat(len(captions), 1, 1, 1)
                pred = pipe.unet(pipe.scheduler.scale_model_input(noisy, t), t, encoder_hidden_states=tokens,
                                 added_cond_kwargs=dict(text_embeds=pooled, time_ids=time_ids),
                                 return_dict=False)[0]
                err = (pred.float() - noise).square()
                records.append(dict(seed=seed, timestep=step, global_mse=err.mean((1, 2, 3)).tolist(),
                                    region_mse=err[..., y, x].mean((1, 2, 3)).tolist()))
        result = {scope: summarize(records, scope) for scope in ("global_mse", "region_mse")}
        reports[key] = dict(**result, draws=records)
        print(key, result, flush=True)
    metadata = dict(model=MODEL, revision=REVISION, source=str(source), anchor=str(anchor),
                    model_size=SIZE, render_size=224, captions=captions, timesteps=TIMES, seeds=SEEDS,
                    peak_mib=round(torch.cuda.max_memory_allocated() / 2**20), results=reports)
    (output / "scores.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.source, args.anchor, args.output)
