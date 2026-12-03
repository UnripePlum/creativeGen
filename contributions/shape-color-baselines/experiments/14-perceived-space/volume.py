"""Conditional 3-D diffusion over the signed field of navigable interior space."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Axis order is depth, height, lateral. Positive values denote air.
SHAPE = (32, 16, 32)
CELL = 0.25
ORIGIN = (-4.0, -0.5, 0.0)
TRUNCATION = 0.75
LABELS = ("recess", "left", "right", "straight")
TIMESTEPS = 1000


def coords(device):
    z, y, x = torch.meshgrid(
        *(torch.arange(n, device=device, dtype=torch.float32) + 0.5 for n in SHAPE),
        indexing="ij",
    )
    return x * CELL + ORIGIN[0], y * CELL + ORIGIN[1], z * CELL + ORIGIN[2]


def batch_inputs(count, device, generator):
    noise = torch.rand((count, 14), generator=generator, device=device)
    kind = torch.randint(len(LABELS), (count,), device=device, generator=generator)
    center = (noise[:, 0] - 0.5) * 1.55
    width = 1.20 + noise[:, 1] * 0.91
    height = 1.98 + noise[:, 2] * 0.64
    return kind, torch.stack((center, width, height), dim=-1), noise


def observation(x, y, apertures):
    center, width, height = apertures.T[:, :, None, None, None]
    dx = width * 0.5 - (x - center).abs()
    dy = torch.minimum(y, height - y)
    return torch.minimum(dx, dy).clamp(-TRUNCATION, TRUNCATION) / TRUNCATION


def procedural_field(x, y, z, kinds, apertures, random):
    """Generate only training examples. The sampler never calls this function."""
    bx = lambda values: values[:, None, None, None]
    center, width, height = (bx(v) for v in apertures.T)
    knobs = [bx(v) for v in random.T]
    is_left, is_right = bx(kinds == 1), bx(kinds == 2)
    bending = is_left | is_right
    direction = torch.where(is_left, -1., 1.)
    turn = 3.12 + 1.65 * knobs[3]
    branch_width = 1.25 + 0.81 * knobs[4]
    span = 1.40 + knobs[5] * 1.84
    endpoint = torch.where(bending, turn + branch_width * 0.47,
                           torch.where(bx(kinds == 0), 0.85 + 1.55 * knobs[6],
                                       4.70 + 2.32 * knobs[7]))
    spread = knobs[8] * 0.54 - 0.12
    blend = ((z - 0.62) / 1.56).clamp(0, 1)
    lateral = width * 0.5 + spread * blend
    ceiling = height + (knobs[9] - 0.30) * 0.62 * blend
    main = torch.minimum(torch.minimum(lateral - (x - center).abs(), endpoint - z),
                         torch.minimum(y, ceiling - y))
    side = direction * (x - center)
    wing = torch.minimum(torch.minimum(side + width * 0.39, span - side),
                         branch_width * 0.5 - (z - turn).abs())
    wing = torch.minimum(wing, torch.minimum(y, height + 0.15 + knobs[10] * 0.47 - y))
    result = torch.maximum(main, torch.where(bending, wing, -10.))
    # Vary a small blind alcove independently of the front view.
    alcove_z = 1.62 + knobs[11] * 1.45
    alcove_x = center + direction * width * 0.50
    alcove = torch.minimum(0.47 + knobs[12] * 0.37 - (x - alcove_x).abs(),
                           0.37 + knobs[13] * 0.43 - (z - alcove_z).abs())
    alcove = torch.minimum(alcove, torch.minimum(y - 0.20, height - 0.35 - y))
    extra = (knobs[5] > 0.62) & (bx(kinds) != 0)
    result = torch.maximum(result, torch.where(extra, alcove, -10.))
    return (result.clamp(-TRUNCATION, TRUNCATION) / TRUNCATION)[:, None]


class Block(nn.Module):
    def __init__(self, cin, cout, width):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1)
        self.norm1 = nn.GroupNorm(4, cout)
        self.norm2 = nn.GroupNorm(4, cout)
        self.affine = nn.Linear(width, 2 * cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1)

    def forward(self, x, embedding):
        h = self.norm1(self.conv1(x))
        scale, shift = self.affine(F.silu(embedding)).chunk(2, dim=1)
        h = h * (1 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        return self.skip(x) + self.norm2(self.conv2(F.silu(h)))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(36, 96), nn.SiLU(), nn.Linear(96, 96))
        self.entry = Block(5, 16, 96)
        self.down = nn.Conv3d(16, 24, 4, stride=2, padding=1)
        self.middle = Block(24, 24, 96)
        self.deeper = nn.Conv3d(24, 40, 4, stride=2, padding=1)
        self.bottleneck = Block(40, 40, 96)
        self.up_small = nn.ConvTranspose3d(40, 24, 4, stride=2, padding=1)
        self.join_small = Block(48, 24, 96)
        self.up = nn.ConvTranspose3d(24, 16, 4, stride=2, padding=1)
        self.join = Block(32, 16, 96)
        self.head = nn.Conv3d(16, 1, 3, padding=1)
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, -math.log(10000), 16)))

    def forward(self, state, t, labels, obs, positions):
        phase = t[:, None] * self.frequencies
        emb = self.time(torch.cat((phase.sin(), phase.cos(), F.one_hot(labels, len(LABELS))), dim=1))
        h1 = self.entry(torch.cat((state, obs[:, None], positions.expand(len(state), -1, -1, -1, -1)), dim=1), emb)
        h2 = self.middle(self.down(h1), emb)
        h3 = self.bottleneck(self.deeper(h2), emb)
        h = self.join_small(torch.cat((self.up_small(h3), h2), dim=1), emb)
        return self.head(F.silu(self.join(torch.cat((self.up(h), h1), dim=1), emb)))


def schedule(device):
    steps = (torch.arange(TIMESTEPS, device=device) + 1) / TIMESTEPS
    return torch.cos((steps + 0.008) / 1.008 * math.pi / 2).square().clamp_min(0.0001)


def positions(x, y, z):
    return torch.stack((x / 4, (y - 1.5) / 2, z / 4 - 1))[None]


def train(out, iterations, batch_size, seed):
    device = "cuda"
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    net = Denoiser().to(device, memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00065, fused=True)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, eta_min=0.00010)
    x, y, z = coords(device)
    positions_grid = positions(x, y, z)
    alpha = schedule(device)
    trend = []
    start = perf_counter()
    for i in range(1, iterations + 1):
        labels, apertures, no = batch_inputs(batch_size, device, rng)
        clean = procedural_field(x, y, z, labels, apertures, no)
        obs = observation(x, y, apertures)
        t = torch.randint(TIMESTEPS, (batch_size,), device=device, generator=rng)
        a = alpha[t, None, None, None, None].sqrt()
        b = (1 - a.square()).sqrt()
        noise = torch.randn(clean.shape, device=device, generator=rng)
        noisy = a * clean + b * noise
        target = a * noise - b * clean
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16):
            result = net(noisy, t, labels, obs, positions_grid)
            error = (result.float() - target).square()
            loss = (error * (1 + 1.6 * (clean.abs() < 0.78))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        lr.step()
        if i == 1 or i % 200 == 0 or i == iterations:
            row = dict(step=i, loss=round(float(loss), 5), seconds=round(perf_counter() - start, 1))
            trend.append(row)
            print(row, flush=True)
            torch.save(net.state_dict(), out / "denoiser.pt")
            settings = dict(seed=seed, steps=iterations, batch_size=batch_size,
                            geometry=list(SHAPE), cell=CELL, curve=trend)
            (out / "training.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


@torch.inference_mode()
def sample(out, seeds, iterations, aperture):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Denoiser().to(device, memory_format=torch.channels_last_3d).eval()
    net.load_state_dict(torch.load(out / "denoiser.pt", weights_only=True, map_location=device))
    x, y, z = coords(device)
    grid = positions(x, y, z)
    alpha = schedule(device)
    jumps = torch.linspace(TIMESTEPS - 1, 0, iterations, device=device).round().long()
    labels = torch.arange(len(LABELS), device=device)
    obs = observation(x, y, torch.tensor([aperture], device=device).expand(len(labels), 3))
    for seed in seeds:
        rng = torch.Generator(device=device).manual_seed(seed)
        # Same starting field for all interpretations of the same aperture.
        initial = torch.randn((1, 1, *SHAPE), generator=rng, device=device)
        state = initial.expand(len(labels), -1, -1, -1, -1).contiguous()
        for i, t in enumerate(jumps):
            a = alpha[t].sqrt()
            b = (1 - alpha[t]).sqrt()
            prediction = net(state, t.expand(len(labels)), labels, obs, grid)
            clean = (a * state - b * prediction).clamp(-1, 1)
            noise = b * state + a * prediction
            if i + 1 < len(jumps):
                next_a = alpha[jumps[i + 1]]
                state = next_a.sqrt() * clean + (1 - next_a).sqrt() * noise
        raw = clean[:, 0].cpu().numpy()
        for name, field in zip(LABELS, raw):
            np.save(out / f"{name}-{seed}.npy", field)
        print(f"Sampled seed {seed}", flush=True)
    (out / "sampling.json").write_text(json.dumps(dict(
        seeds=seeds, steps=iterations, aperture=aperture, labels=LABELS), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", type=int, default=0)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--train-seed", type=int, default=70940)
    parser.add_argument("--seeds", nargs="+", type=int, default=[260, 710, 911, 2848])
    parser.add_argument("--sample-steps", type=int, default=40)
    parser.add_argument("--aperture", nargs=3, type=float, default=(0., 1.62, 2.26))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.train:
        train(args.out, args.train, args.batch, args.train_seed)
    sample(args.out, args.seeds, args.sample_steps, args.aperture)
