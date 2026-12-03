"""Probe SDXL's color-caption preferences using matched noise prediction trials."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
from gradient_print import MODEL, REVISION, model


COLORS = ("red", "cyan", "gray", "brown", "green")
SIZE = (576, 384)
TIMESTEPS = (210, 340, 470, 600, 730, 860)
REPEATS = 5
SEED = 791312
PLAIN = "A color photograph of {color} tomatoes on a ceramic plate."
LIT = "A color photograph of tomatoes with {color} skin on a ceramic plate, under cyan-tinted lighting."
SWATCH = "A close-up photograph of a {color} color swatch, evenly lit."


def latent(vae, image):
    pixels = np.asarray(image.resize(SIZE, Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1
    batch = torch.as_tensor(pixels, device="cuda").permute(2, 0, 1)[None]
    return vae.encode(batch).latent_dist.mode() * vae.config.scaling_factor


def evaluate(pipe, clean, cond, trial_noise, t, colors):
    tokens, pooled = cond
    alpha = pipe.scheduler.alphas_cumprod[t].to("cuda")
    noisy = (alpha.sqrt() * clean + (1 - alpha).sqrt() * trial_noise).to(torch.float16)
    times = torch.tensor([[SIZE[1], SIZE[0], 0, 0, SIZE[1], SIZE[0]]] * len(colors),
                         device="cuda", dtype=torch.float16)
    output = pipe.unet(noisy.expand(len(colors), -1, -1, -1), t,
                       encoder_hidden_states=tokens,
                       added_cond_kwargs=dict(text_embeds=pooled, time_ids=times),
                       return_dict=False)[0]
    error = (output.float() - trial_noise).square().mean(dim=(1, 2, 3))
    return error.cpu().numpy()


def summarize(errors):
    values = np.stack(errors)
    n = len(values)
    means = values.mean(0)
    indices = np.random.default_rng(3858).integers(0, n, size=(5000, n))
    diff = values[:, COLORS.index("red")] - values[:, COLORS.index("cyan")]
    return {
        "averages": dict(zip(COLORS, (float(m) for m in means))),
        "ranking": [COLORS[i] for i in np.argsort(means)],
        "per_trial_wins": {c: int((np.argmin(values, axis=1) == i).sum()) for i, c in enumerate(COLORS)},
        "red_minus_cyan": float(diff.mean()),
        "red_minus_cyan_bootstrap_95pct": np.quantile(diff[indices].mean(axis=1), [0.025, 0.975]).tolist(),
    }


@torch.inference_mode()
def main(out):
    stem = out / "final"
    red = Image.open(stem / "tomato-113-baseline.png").convert("RGB")
    test = Image.open(stem / "tomato-113.png").convert("RGB")
    patch = test.crop((525, 301, 549, 325)).resize(SIZE, Image.Resampling.NEAREST)
    res = out / "sdxl-color-probe"
    res.mkdir(parents=True, exist_ok=True)
    trials = (
        ("actual_red_control", red, PLAIN),
        ("illusion_plain", test, PLAIN),
        ("illusion_cyan_light", test, LIT),
        ("isolated_patch", patch, SWATCH),
    )

    pipe = model()
    er = {}
    for template in (PLAIN, LIT, SWATCH):
        pipe.text_encoder.to("cuda")
        pipe.text_encoder_2.to("cuda")
        tokens, _, pooled, _ = pipe.encode_prompt([template.format(color=c) for c in COLORS],
                                                   device="cuda", do_classifier_free_guidance=False)
        er[template] = (tokens, pooled)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    pipe.vae.to("cuda", dtype=torch.float32)
    latents = {name: latent(pipe.vae, image) for name, image, _ in trials}
    pipe.vae.to("cpu")
    pipe.unet.to("cuda")
    pipe.unet.eval()
    random = torch.Generator().manual_seed(SEED)
    all_noise = [torch.randn((1, 4, SIZE[1]//8, SIZE[0]//8), generator=random).to("cuda")
                 for _ in range(len(TIMESTEPS) * REPEATS)]
    rows = []
    reports = {}
    for name, _, template in trials:
        loss = []
        for i, t in enumerate(TIMESTEPS):
            ts = torch.tensor(t, dtype=torch.long, device="cuda")
            for j in range(REPEATS):
                noise = all_noise[i * REPEATS + j]
                val = evaluate(pipe, latents[name], er[template], noise, ts, COLORS)
                loss.append(val)
                rows.extend((name, t, j, color, float(l)) for color, l in zip(COLORS, val))
        reports[name] = summarize(loss)
        print(name, reports[name], flush=True)
    with (res / "trials.csv").open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(("condition", "timestep", "repeat", "color", "noise_prediction_mse"))
        writer.writerows(rows)
    config = dict(model=MODEL, revision=REVISION, seed=SEED, timesteps=TIMESTEPS,
                  repeats_per_timestep=REPEATS, size=SIZE,
                  prompts={name: template for name, _, template in trials},
                  colors=COLORS, results=reports)
    (res / "scores.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
