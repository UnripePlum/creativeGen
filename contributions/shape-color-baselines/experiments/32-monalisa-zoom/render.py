"""Generate textures while constraining the thumbnail of each clean prediction."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F


PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT / ".venv/huggingface"))
sys.path.insert(0, str(PROJECT / "experiments/12-gradient-print"))
from gradient_print import MODEL, REVISION, decode, model, predict, to_image


WIDTH, HEIGHT = 640, 960
STEPS, SEED = 28, 2048
PROMPT = (
    "A macro photograph of parallel vertical strands of translucent colored glass, intense narrow color "
    "reflections on individual filaments, fine dark gaps, edge-to-edge abstract material study"
)
NEGATIVE = "letters, text, watermark, picture frame, museum wall"
SOURCES = {
    "94": "name-94-crop.png",
    "391": "soft-sfumato-391-crop.png",
}


def thumbnail(rgb, width):
    size = (round(HEIGHT * width / WIDTH), width)
    return F.interpolate(rgb, size=size, mode="bilinear", align_corners=False, antialias=True)


def rgb_tensor(img):
    return torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].to(device="cuda", dtype=torch.float32) / 255


def conditioning(pipe, prompt, negative):
    pipe.text_encoder.to("cuda")
    pipe.text_encoder_2.to("cuda")
    with torch.no_grad():
        pos, neg, pooled, neg_pooled = pipe.encode_prompt(prompt, negative_prompt=negative, device="cuda")
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    time = torch.tensor([[HEIGHT, WIDTH, 0, 0, HEIGHT, WIDTH]] * 2, dtype=torch.float16, device="cuda")
    return dict(tokens=torch.cat((neg, pos)), text=torch.cat((neg_pooled, pooled)), time=time)


def encode(pipe, rgb):
    return pipe.vae.encode(rgb * 2 - 1).latent_dist.mode() * pipe.vae.config.scaling_factor


class Apertures:
    """Measure transmitted color through narrow vertical openings."""

    def __init__(self, count, low_width, half_width):
        self.shape = (round(HEIGHT * low_width / WIDTH), count)
        phase = ((torch.arange(WIDTH, device="cuda") + 0.5) * count / WIDTH).remainder(1)
        distance = (phase - 0.25).abs()
        self.openings = ((half_width - distance) / 0.045).clamp(0, 1).view(1, 1, 1, WIDTH)
        self.fill = F.adaptive_avg_pool2d(self.openings, (1, count))

    def measure(self, rgb):
        return F.adaptive_avg_pool2d(rgb, self.shape)

    def target(self, anchor):
        return self.measure(anchor) * self.fill

    def project(self, rgb, target):
        visible = rgb * self.openings
        residual = target - self.measure(visible)
        along = F.interpolate(residual / self.fill, size=(HEIGHT, self.shape[1]), mode="bilinear", align_corners=False)
        delta = F.interpolate(along, size=(HEIGHT, WIDTH), mode="nearest-exact")
        return (rgb + delta).clamp(0, 1) * self.openings


class Signal(Apertures):
    """Maintain a narrow white-and-RGB pulse in each vertical measurement band."""

    def __init__(self, count, low_width, gain):
        self.shape = (round(HEIGHT * low_width / WIDTH), count)
        self.gain = gain
        pitch = count / WIDTH
        centers = (torch.arange(WIDTH, device="cuda") + 0.5) * pitch
        self.band = centers.long()
        self.left = (centers - self.band - pitch / 2).view(1, 1, 1, WIDTH)
        self.right = self.left + pitch
        self.palette = self.left.new_tensor([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def target(self, anchor):
        return self.measure(anchor) * self.gain

    def project(self, rgb, target):
        samples = F.interpolate(target, size=(HEIGHT, self.shape[1]), mode="bilinear", align_corners=False)
        white = samples.amin(dim=1, keepdim=True)
        widths = torch.cat((white, samples - white), dim=1)[..., self.band]
        local_color = F.adaptive_avg_pool2d(rgb, (HEIGHT, self.shape[1]))[..., self.band]
        offset = 0.08 + 0.05 * torch.tanh(3 * (local_color[:, :1] - local_color[:, 2:]))
        ends = offset + widths.cumsum(dim=1)
        starts = ends - widths
        overlap = (torch.minimum(self.right, ends) - torch.maximum(self.left, starts)).clamp_min(0)
        levels = overlap / (self.right - self.left)
        carrier = torch.einsum("bkhw,kc->bchw", levels, self.palette)
        detail = rgb.amax(dim=1, keepdim=True) - local_color.amax(dim=1, keepdim=True)
        return (carrier * (0.96 + 0.28 * detail)).clamp(0, 1)


@torch.no_grad()
def denoise(pipe, condition, initial, timesteps, target, weight, low_width, updates, apertures):
    scheduler = pipe.scheduler
    alphas = scheduler.alphas_cumprod.to(initial.device)
    state = initial.clone()
    edits = []
    for index, timestep in enumerate(timesteps, start=1):
        eps = predict(pipe.unet, state, timestep, condition).float()
        after = scheduler.step(eps, timestep, state.float(), eta=0, return_dict=False)[0]
        if weight and index in updates:
            alpha = alphas[timestep]
            clean = (state.float() - (1 - alpha).sqrt() * eps) / alpha.sqrt()
            rgb = decode(pipe.vae, clean).clamp(0, 1)
            if apertures is None:
                residual = target - thumbnail(rgb, low_width)
                correction = F.interpolate(residual, size=(HEIGHT, WIDTH), mode="bicubic", align_corners=False)
                proposed = (rgb + weight * correction).clamp(0, 1)
            else:
                residual = target - apertures.measure(rgb)
                proposed = torch.lerp(rgb, apertures.project(rgb, target), weight)
            old, new = encode(pipe, torch.cat((rgb, proposed))).chunk(2)
            delta = new - old
            assert torch.isfinite(delta).all()
            after = after + alphas[timesteps[index]].sqrt() * delta
            edits.append(dict(step=index, estimate_error=residual.abs().mean().item(), rms=delta.square().mean().sqrt().item()))
        state = after.half()
    return decode(pipe.vae, state).clamp(0, 1), edits


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    pipe = model()
    condition = conditioning(pipe, args.prompt, args.negative)
    pipe.unet.to("cuda").eval()
    pipe.vae.to("cuda", dtype=torch.float32).eval()
    pipe.vae.enable_slicing()
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    passes = STEPS if args.from_noise else int(STEPS * args.strength)
    timesteps = pipe.scheduler.timesteps[-passes:]
    updates = tuple(round(passes * share / 18) for share in (7, 10, 13, 16))
    apertures = Apertures(args.apertures, args.low_width, args.aperture_half_width) if args.apertures else None
    if args.signal_gain:
        apertures = Signal(args.apertures, args.low_width, args.signal_gain)
    if apertures is not None:
        updates = tuple(range(6, passes, 3)) + ((passes - 1,) if (passes - 1) % 3 else ())
    noise = torch.randn((1, 4, HEIGHT // 8, WIDTH // 8), generator=torch.Generator().manual_seed(SEED)).to("cuda")
    weights = tuple(args.weights) if args.skip_control else (0.0, *args.weights)
    images = []
    sources = args.portraits if args.portraits else PROJECT / "runs/e30-monalisa-text/refine"
    for name in args.anchors:
        source_path = sources / (f"{args.checkpoint_stem}-{name}.png" if args.portraits else SOURCES[name])
        with Image.open(source_path) as image:
            source = ImageOps.fit(image.convert("RGB"), (WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        source.save(args.output / f"{name}-anchor.png")
        rgb = rgb_tensor(source)
        exposed = (rgb.pow(args.exposure_gamma) * args.exposure_gain).clamp(0, 1)
        target = thumbnail(rgb, args.low_width) if apertures is None else apertures.target(exposed)
        with torch.no_grad():
            if args.from_noise:
                initial = (noise * pipe.scheduler.init_noise_sigma).half()
            else:
                initial = pipe.scheduler.add_noise(encode(pipe, rgb), noise, timesteps[:1]).half()
        for weight in weights:
            final, edits = denoise(pipe, condition, initial, timesteps, target, weight, args.low_width, updates, apertures)
            observed = thumbnail(final, args.low_width) if apertures is None else apertures.measure(final)
            error = (observed - target).abs().mean().item()
            filename = f"{name}-{int(round(weight * 100)):02d}.png"
            to_image(final).save(args.output / filename)
            images.append(dict(file=filename, anchor=name, source=source_path.name, weight=weight,
                               thumbnail_mae=error, edits=edits))
            print(f"{filename} thumbnail error {error:.4f}", flush=True)

    metrics = dict(model=MODEL, revision=REVISION, size=[WIDTH, HEIGHT], seed=SEED, steps=STEPS,
                   strength=args.strength, passes=passes, updates=updates, low_width=args.low_width,
                   prompt=args.prompt, negative=args.negative, apertures=args.apertures,
                   aperture_half_width=args.aperture_half_width, exposure_gamma=args.exposure_gamma,
                   exposure_gain=args.exposure_gain, signal_gain=args.signal_gain, from_noise=args.from_noise, images=images,
                   peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20))
    (args.output / "settings.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--anchors", choices=tuple(SOURCES), nargs="+", default=list(SOURCES))
    parser.add_argument("--low-width", type=int, default=64)
    parser.add_argument("--strength", type=float, default=0.65)
    parser.add_argument("--from-noise", action="store_true")
    parser.add_argument("--weights", type=float, nargs="+", default=[0.45, 0.70])
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--negative", default=NEGATIVE)
    parser.add_argument("--apertures", type=int, default=0)
    parser.add_argument("--aperture-half-width", type=float, default=0.205)
    parser.add_argument("--signal-gain", type=float, default=0)
    parser.add_argument("--exposure-gamma", type=float, default=1.0)
    parser.add_argument("--exposure-gain", type=float, default=1.0)
    parser.add_argument("--skip-control", action="store_true")
    parser.add_argument("--portraits", type=Path)
    parser.add_argument("--checkpoint-stem", default="step-100")
    args = parser.parse_args()
    if args.signal_gain and (args.apertures < 1 or not 0 < args.signal_gain <= 0.4):
        parser.error("--signal-gain requires positive --apertures and a gain in (0, 0.4]")
    main(args)
