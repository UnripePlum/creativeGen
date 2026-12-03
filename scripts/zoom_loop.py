"""Endless zoom: sample a cyclic zoom stack with SDXL per (chain, seed) and render the loop video.

Writes, per chain/seed under ``output_subdir``: level_<i>.png, stack.png (levels side by side),
loop.mp4 (zoom through every level and back to the start), and one manifest record. Every sample is
kept; choosing among them is for people.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio.v2 as imageio
import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png
from shadowgen.zoom.stack import zoom_frame


def write_video(stack: torch.Tensor, factor: int, spec, path: Path) -> Path:
    n = len(stack)
    frames_per_level = int(round(float(spec["fps"]) * float(spec["seconds_per_level"])))
    total = n * frames_per_level * int(spec["loops"])
    frames = []
    for k in range(total):
        f = zoom_frame(stack, k / frames_per_level, factor, int(spec["size_px"]))
        frames.append((f.permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=int(spec["fps"]), codec="libx264", quality=8)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment

    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.models.registry import load_sdxl
    from shadowgen.zoom.sampler import ZoomSampleSpec, sample_stack

    sdxl = SDXLAdapter(load_sdxl(cfg), cfg.models.sdxl.resolution)
    spec = ZoomSampleSpec.from_mapping(ex["sample"])
    out_root = cfg.paths.outputs / ex["output_subdir"]
    snapshot = config_to_dict(cfg)
    for name, chain in ex["chains"].items():
        prompts = [str(p) + str(ex["style"]) for p in chain]
        for seed in ex["seeds"]:
            t0 = time.monotonic()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            out = out_root / name / f"s{seed}"
            stack = sample_stack(sdxl, prompts, str(ex["negative"]), spec, torch.Generator().manual_seed(int(seed)),
                                 lambda m: print(f"[{name} s{seed}] {m}", flush=True))
            files = [save_png(stack[i].cpu(), out / f"level_{i}.png") for i in range(len(stack))]
            files.append(save_png(torch.cat(list(stack.cpu()), dim=-1), out / "stack.png"))
            files.append(write_video(stack, spec.factor, ex["video"], out / "loop.mp4"))
            secs = time.monotonic() - t0
            peak = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else None
            append_record(cfg.paths.manifest, RunRecord(
                ex["stage"], int(seed), {"run": snapshot, "chain": name, "prompts": prompts},
                [str(f) for f in files], {"levels": len(prompts), "factor": spec.factor},
                runtime_s=secs, peak_vram_mib=peak, notes="every sample kept; no selection"))
            print(f"{name} s{seed}: {secs / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
