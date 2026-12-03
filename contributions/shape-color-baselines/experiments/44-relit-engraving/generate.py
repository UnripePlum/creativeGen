"""Condition two SDXL images on the shading of one integrable height field."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "32-monalisa-zoom"))
from render import MODEL, REVISION, conditioning, decode, encode, model, predict, to_image


SIZE = 640
NEGATIVE = "text, watermark, border, color, separate panels, collage, photorealism"
DESCRIPTIONS = {
    "kinship": (
        "isolated bright ivory luna moth with huge beautiful wings and long tails, one front-facing moth in "
        "the center of completely pure matte black background. Fine white engraving, silhouette fully in frame, "
        "gallery-quality linocut with no frame or background decorations, no gray paper",
        "isolated bright ivory open-wing bat skeleton, distinct little skull, ribcage and long finger bones "
        "splayed outward, centered diagram in the middle of completely pure matte black background. Fine white "
        "engraving, the outline fully in frame, no frame or background decorations, no gray paper",
    ),
    "nocturne": (
        "high contrast linocut, one red fox in profile in bright ivory on solid black, distinct pointed ears "
        "and long sweeping tail, friendly silhouette, elegant fine engraved highlights, black background",
        "high contrast linocut, one flying barn owl seen from the front in bright ivory on solid black, "
        "wide open wings and bright heart shaped face, elegant fine engraved highlights, black background",
    ),
    "weather": (
        "monochrome gray engraved woodcut, a huge crashing sea wave with bright intricate horizontal parallel foam "
        "lines across dark water, the complete wave clearly visible, light gray ink with charcoal shadows",
        "monochrome gray engraved woodcut, an array of long bright straight vertical streaks and spires "
        "of falling rain over a massive dark gothic city, terminal at bottom, light gray ink with charcoal shadows",
    ),
    "eclipse": (
        "monochrome intaglio illustration of the sun, a bright round disk centered with clear long "
        "horizontal sun rays shining left and right, dark graphite paper, bright white drypoint linework",
        "monochrome intaglio illustration of a bright tall crescent moon at center with vertical icy "
        "rays falling down, dark graphite paper, bright white drypoint linework",
    ),
    "wild": (
        "gray intaglio of an ocean wave seen in profile, one white horizontal arc of seafoam rolling "
        "above a wide expanse of dark striped water, fine silver threads, wide tonal range",
        "gray intaglio of an owl face with large bright eyes, symmetrical, long densely engraved feathers "
        "flowing vertically downward, fine silver threads, dark graphite shadows",
    ),
}


class Relief:
    """Minimum-squares integration of edges followed by Lambertian rendering."""

    def __init__(self, count, device):
        frequency = 2j * math.pi
        fx = torch.fft.rfftfreq(count, device=device)[None, :]
        fy = torch.fft.fftfreq(count, device=device)[:, None]
        self.dx = torch.exp(frequency * fx) - 1
        self.dy = torch.exp(frequency * fy) - 1
        self.denominator = (self.dx.abs().square() + self.dy.abs().square()).clamp_min(1e-8)
        self.count = count
        self.elevation = 30 * math.pi / 180
        self.ambient = 0.08

    def integrate(self, slopes):
        px, py = torch.fft.rfft2(slopes.float()).unbind(0)
        height = (self.dx.conj() * px + self.dy.conj() * py) / self.denominator
        return torch.fft.irfft2(height, s=(self.count, self.count))

    def render(self, height, azimuth):
        px = height.roll(-1, -1) - height
        py = height.roll(-1, -2) - height
        nz = (1 + px.square() + py.square()).rsqrt()
        dot = nz * (math.sin(self.elevation) - math.cos(self.elevation) *
                    (math.cos(azimuth) * px + math.sin(azimuth) * py))
        return self.ambient + (1 - self.ambient) * dot.clamp(0, 1)

    def fit(self, grayscale, keep_height=True):
        baseline = self.ambient + (1 - self.ambient) * math.sin(self.elevation)
        gain = (1 - self.ambient) * math.cos(self.elevation)
        slopes = (baseline - grayscale) / gain
        for direction in (0, 1):
            # A periodic height field integrates to zero along every scanline.
            axis = -1 if direction == 0 else -2
            slopes[direction] -= slopes[direction].mean(dim=axis, keepdim=True)
        height = self.integrate(slopes)
        return height if keep_height else None, torch.stack([self.render(height, a) for a in (0, math.pi / 2)])


class Facets:
    """One shallow patterned surface with two orientations of specular facets."""

    def __init__(self, count, device, refine=False, shadow=0):
        self.count = count
        self.refine = refine
        self.shadow = shadow
        self.cell = 16 if shadow else 8
        self.period = self.cell * 4
        self.roughness = 72
        self.peak = math.tan(math.pi / 8)
        # Each ridge returns to the zero-height boundary of the cell.
        x = torch.arange(self.cell, device=device, dtype=torch.float32)
        ridge = self.peak * torch.minimum(x, self.cell - 1 - x)
        window = ((torch.minimum(x, self.cell - 1 - x)) / 1.5).clamp(0, 1)
        if self.shadow:
            phase = x.remainder(4)
            ridge = self.peak * torch.minimum(phase, 3 - phase)
            window = (torch.minimum(x, self.cell - 1 - x) / 3).clamp(0, 1)
            self.roughness = 118
        self.shape_x = window[:, None] * ridge[None, :]
        self.shape_y = self.shape_x.T.contiguous()
        bayer = torch.tensor([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                             device=device, dtype=torch.float32)
        self.pattern = (bayer + .5).repeat(count // self.period, count // self.period) / 16
        self.reference = self.render(self.shape_x, 0).mean().item()
        self.floor = self.render(torch.zeros_like(self.shape_x), 0).mean().item()
        off_axis = self.render(self.shape_x, math.pi / 2).mean().item()
        self.leak = (off_axis - self.floor) / (self.reference - self.floor)

    def render(self, height, azimuth):
        dx = height.roll(-1, -1) - height
        dy = height.roll(-1, -2) - height
        nz = (1 + dx.square() + dy.square()).rsqrt()
        a = math.pi / 8
        half_dot = nz * (math.cos(a) - math.sin(a) *
                         (math.cos(azimuth) * dx + math.sin(azimuth) * dy))
        return (half_dot.clamp(0, 1).pow(self.roughness) * .94 + .022).clamp(0, 1)

    def fit(self, grayscale, keep_height=True):
        cells = self.count // self.cell
        amounts = F.adaptive_avg_pool2d(grayscale[None], (cells, cells))[0].clamp(0, 1)
        if self.shadow:
            amounts = ((amounts - self.shadow) / (1 - self.shadow)).clamp(0, 1)
            amounts = ((amounts - self.leak * amounts.flip(0)) / (1 - self.leak**2)).clamp(0, 1)
        amounts = amounts / amounts.sum(0).clamp_min(1)
        first = self.pattern < amounts[0]
        second = (self.pattern >= amounts[0]) & (self.pattern < amounts.sum(0))
        height = None
        if keep_height:
            heights = first[..., None, None] * self.shape_x + second[..., None, None] * self.shape_y
            height = heights.permute(0, 2, 1, 3).reshape(self.count, self.count)
        if self.refine:
            background = ~(first | second)
            proposals = (self.shape_x, self.shape_y, torch.zeros_like(self.shape_x))
            flags = (first, second, background)
            cell_views = torch.stack([sum(self.render(face, azimuth).mean() * mask
                                          for face, mask in zip(proposals, flags))
                                      for azimuth in (0, math.pi / 2)])
            return height, self.finish_cells(cell_views)
        return height, self.measure(height)

    def finish_cells(self, cell_views):
        measured = F.avg_pool2d(F.pad(cell_views[None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        measured = F.interpolate(measured, (SIZE, SIZE), mode="bilinear", align_corners=False)[0]
        return ((measured - self.floor) / (self.reference - self.floor)).clamp(0, 1)

    def measure(self, height, azimuths=(0, math.pi / 2)):
        render = torch.stack([self.render(height, a) for a in azimuths])
        if self.refine:
            return self.finish_cells(F.avg_pool2d(render, self.cell, self.cell))
        measured = F.avg_pool2d(render[None], self.period, self.cell, padding=self.period // 2,
                                count_include_pad=False)
        measured = F.interpolate(measured, (SIZE, SIZE), mode="bilinear", align_corners=False)[0]
        return ((measured - self.floor) / (self.reference - self.floor)).clamp(0, 1)


def grayscale(images):
    return (images * images.new_tensor([.2126, .7152, .0722])[None, :, None, None]).sum(1)


@torch.no_grad()
def sample(pipe, contexts, initial, surface, mode, strength):
    states = [initial.clone(), initial.roll((11, 17), (-2, -1))]
    times = pipe.scheduler.timesteps
    alphas = pipe.scheduler.alphas_cumprod.to("cuda")
    residuals = []
    for step, timestep in enumerate(times, 1):
        noise = [predict(pipe.unet, state, timestep, context).float()
                 for state, context in zip(states, contexts)]
        updates = [pipe.scheduler.step(n, timestep, state.float(), eta=0)
                   for n, state in zip(noise, states)]
        after = torch.cat([u.prev_sample for u in updates])
        joint_update = mode == "joint" and 3 <= step < len(times) - 2 and step % 2 == 1
        subtle_update = mode in ("subtle", "single-guide") and 9 <= step < len(times) - 2 and step % 3 == 0
        if joint_update or subtle_update:
            clean = decode(pipe.vae, torch.cat([u.pred_original_sample for u in updates])).clamp(0, 1)
            target = grayscale(clean)
            keep_height = not getattr(surface, "refine", False)
            if mode == "single-guide":
                first = target.clone()
                first[1].zero_()
                second = target.clone()
                second[0].zero_()
                _, isolated_first = surface.fit(first, keep_height=keep_height)
                _, isolated_second = surface.fit(second, keep_height=keep_height)
                rendered = torch.stack((isolated_first[0], isolated_second[1]))
            else:
                _, rendered = surface.fit(target, keep_height=keep_height)
            preview = rendered[:, None].expand(-1, 3, -1, -1)
            if subtle_update:
                correction = F.avg_pool2d(preview - clean, 16)
                correction = F.interpolate(correction, (SIZE, SIZE), mode="bilinear", align_corners=False)
                revised = (clean + strength * correction).clamp(0, 1)
            else:
                revised = torch.lerp(clean, preview, strength)
            correction = torch.cat([encode(pipe, r[None]) - encode(pipe, p[None])
                                    for r, p in zip(revised, clean)])
            after = after + alphas[times[step]].sqrt() * correction
            residuals.append(round((target - rendered).abs().mean().item(), 5))
        states = list(after.half().split(1))
    desired = decode(pipe.vae, torch.cat(states)).clamp(0, 1)
    return desired, residuals


def main(args):
    args.output.mkdir(exist_ok=True, parents=True)
    pipe = model()
    contexts = [conditioning(pipe, prompt, NEGATIVE) for prompt in DESCRIPTIONS[args.pair]]
    for context in contexts:
        context["time"][:] = context["time"].new_tensor([SIZE, SIZE, 0, 0, SIZE, SIZE])
    pipe.unet.to("cuda").eval().requires_grad_(False)
    pipe.vae.to("cuda", dtype=torch.float32).eval().requires_grad_(False)
    pipe.vae.enable_slicing()
    pipe.scheduler.set_timesteps(args.steps, device="cuda")
    if args.surface == "relief":
        surface = Relief(SIZE, "cuda")
    else:
        surface = Facets(SIZE * args.scale, "cuda", refine=args.scale > 1, shadow=args.shadow)
    settings = dict(model=MODEL, revision=REVISION, prompts=DESCRIPTIONS[args.pair],
                    negative=NEGATIVE, steps=args.steps, strength=args.strength, size=SIZE,
                    surface=args.surface, scale=args.scale, shadow=args.shadow, runs={})
    for seed in args.seeds:
        initial = torch.randn((1, 4, SIZE // 8, SIZE // 8), generator=torch.Generator().manual_seed(seed))
        initial = initial.to("cuda", torch.float16) * pipe.scheduler.init_noise_sigma
        for mode in args.methods:
            target, residuals = sample(pipe, contexts, initial, surface, mode, args.strength)
            height, rendered = surface.fit(grayscale(target))
            name = f"{seed}-{mode}"
            output = args.output / name
            output.mkdir(exist_ok=True)
            np.save(output / "height.npy", height.cpu().numpy())
            for i in range(2):
                to_image(target[i:i + 1]).save(output / f"target-{i + 1}.png")
                scalar = (rendered[i].clamp(0, 1) * 255).round().byte().cpu().numpy()
                Image.fromarray(scalar).save(output / f"light-{i + 1}.png")
                if args.surface == "facets":
                    raw = surface.render(height, i * math.pi / 2)
                    Image.fromarray((raw * 255).round().byte().cpu().numpy()).save(output / f"facets-{i + 1}.png")
            expected = ((grayscale(target) - args.shadow) / (1 - args.shadow)).clamp(0, 1)
            settings["runs"][name] = dict(mae=(expected - rendered).abs().mean().item(),
                                         projection_mae=residuals)
            print(args.pair, name, settings["runs"][name], flush=True)
            (args.output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Peak allocated GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", choices=DESCRIPTIONS, default="eclipse")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--strength", type=float, default=.78)
    parser.add_argument("--surface", choices=("relief", "facets"), default="relief")
    parser.add_argument("--scale", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--shadow", type=float, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[391])
    parser.add_argument("--methods", choices=("joint", "subtle", "single-guide", "separate"), nargs="+",
                        default=["joint", "separate"])
    main(parser.parse_args())
