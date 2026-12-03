"""Fit a procedural control to the same budget and broad-view loss as SDXL."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from protocol import BANDS, CONTROL_SEED, HEIGHT, PALETTE, PITCH, WIDTH, expand, raster, save, support
from sample import far_view, tensor


def fit(budget, iterations, motion_weight):
    torch.set_num_threads(6)
    target = expand(budget)
    widths, travel = (torch.as_tensor(x, dtype=torch.float32) for x in support(target))
    x = torch.arange(PITCH)
    color = torch.as_tensor(PALETTE)
    goal = far_view(F.interpolate(tensor(budget, "cpu"), (HEIGHT, WIDTH), mode="bilinear", align_corners=False))
    rng = np.random.default_rng(CONTROL_SEED)
    knots = torch.as_tensor(rng.normal(0, .16, (1, BANDS, 84)), dtype=torch.float32).requires_grad_()
    optimizer = torch.optim.Adam([knots], lr=0.05)

    def render():
        fraction = 0.5 + 0.34 * F.interpolate(knots, size=HEIGHT, mode="linear", align_corners=False).tanh()[0].T
        ends = 1 + (fraction * travel)[..., None] + widths.cumsum(dim=2)
        starts = ends - widths
        coverage = (torch.minimum(x + 1, ends[..., None]) - torch.maximum(x, starts[..., None])).clamp_min(0)
        rgb = torch.einsum("hbkx,kc->hbxc", coverage, color).reshape(HEIGHT, WIDTH, 3)
        return fraction, rgb.permute(2, 0, 1)[None]

    error = []
    for index in range(iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        fraction, rgb = render()
        far_loss = F.l1_loss(far_view(rgb), goal)
        error.append(far_loss.item())
        if index == iterations:
            break
        curve = knots[..., 2:] - 2 * knots[..., 1:-1] + knots[..., :-2]
        speed = knots[..., 1:] - knots[..., :-1]
        loss = far_loss + 0.0012 * curve.square().mean()
        loss = loss + 0.00055 * knots.square().mean() + motion_weight * speed.square().mean()
        loss.backward()
        optimizer.step()
    return raster(target, fraction.detach().numpy()), dict(
        iterations=iterations, initial=error[0], final=error[-1], motion_weight=motion_weight)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--motion-weight", type=float, default=0.0)
    parser.add_argument("--name", default="rule-fitted", choices=("rule-fitted", "rule-regularized"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    image, record = fit(np.load(args.budget, allow_pickle=False), args.iterations, args.motion_weight)
    save(image, args.output / f"{args.name}.png")
    metadata = "fit.json" if args.name == "rule-fitted" else "fit-regularized.json"
    (args.output / metadata).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(record)
