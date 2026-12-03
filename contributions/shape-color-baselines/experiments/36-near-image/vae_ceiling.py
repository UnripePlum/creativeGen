"""Separate a decoding bottleneck from an imperfect denoising constraint."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "32-monalisa-zoom"))
from render import MODEL, REVISION, decode, encode, model, rgb_tensor, to_image

sys.path.insert(0, str(EXPERIMENTS / "35-controlled-illusion"))
from compare import read, thumbnail, values


def display(rgb):
    return F.interpolate(rgb, size=(120,80), mode="bicubic", align_corners=False, antialias=True)


def refine(vae, before, target, updates):
    latent = before.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=0.06)
    preview = display(target)
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        pred = decode(vae, latent).clamp(0,1)
        residual = pred - target
        horizontal = residual[:,:,:,1:] - residual[:,:,:,:-1]
        loss = residual.abs().mean() + 1.8 * (display(pred) - preview).abs().mean() + 0.44 * horizontal.abs().mean()
        loss.backward()
        if not torch.isfinite(latent.grad).all():
            raise FloatingPointError("Nonfinite VAE gradient during latent fit")
        optimizer.step()
    return latent.detach()


def measure(image, target, reference):
    rgb = values(image)
    active = rgb.max(axis=2) > 31/255
    palette = np.array([[1,1,1],[1,0,0],[0,1,0],[0,0,1]],dtype=np.float32)
    distances = ((rgb[active,None] - palette[None])**2).sum(axis=2).min(axis=1)
    return dict(native_mae=float(np.abs(rgb-values(target)).mean()),
                display_mae=float(np.abs(values(thumbnail(image,80)) - values(thumbnail(reference,80))).mean()),
                primary_fraction=float((distances < 0.09).mean()))


def main(reference_path, output, widths, updates):
    output.mkdir(exist_ok=True, parents=True)
    pipe = model()
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    pipe.vae.enable_tiling()
    reference = read(reference_path)
    results = {}
    for width in widths:
        target = reference.resize((width, round(width*1.5)), Image.Resampling.LANCZOS)
        tensor = rgb_tensor(target)
        with torch.no_grad():
            latent = encode(pipe, tensor)
            reconstructed = to_image(decode(pipe.vae, latent))
        fitted = refine(pipe.vae, latent, tensor, updates)
        with torch.no_grad():
            achieved = to_image(decode(pipe.vae, fitted))
        reconstructed.save(output / f"{width}-roundtrip.png")
        achieved.save(output / f"{width}-fit.png")
        results[width] = dict(roundtrip=measure(reconstructed, target, reference),
                              fit=measure(achieved, target, reference))
        print(width, results[width], flush=True)
    document = dict(model=MODEL, revision=REVISION, input=reference_path.name, updates=updates,
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20), results=results)
    (output / "settings.json").write_text(json.dumps(document, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--widths", type=int, nargs="+", default=[512, 672, 960])
    parser.add_argument("--updates", type=int, default=20)
    args = parser.parse_args()
    if any(width <= 0 or width % 16 for width in args.widths) or args.updates < 1:
        parser.error("Use positive widths divisible by 16 and at least one optimizer update")
    main(args.reference, args.output, args.widths, args.updates)
