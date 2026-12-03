"""Run the trained module on rendered scenes and write raw / lines / composite images.

Contract
--------
``sample_dir_name(checkpoint, sample, all_subjects, label) -> str``
    Folder name of one sampling run: checkpoint, guidance tag, ``_all`` for the wide sweep and
    ``_<label>`` when a label is set (so a follow-up run never writes into another run's folder).
``load_scene(directory, device) -> Scene``   from the ``scene.layers`` file contract.
``draw_scene(parts, scene, prompt, seeds, spec, out_dir) -> list[Drawn]``
    One sample per seed (generator seeded with that seed alone, so a seed reproduces its image
    whatever the batch). Writes ``s<seed>_raw.png`` (model output), ``s<seed>_lines.png`` (ink on
    white) and ``s<seed>_composite.png`` (ink + rendered shadow + object) under ``out_dir``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from shadowgen.report.images import save_png
from shadowgen.scene.layers import load_layers
from shadowgen.shadowink import diffusion, ink
from shadowgen.shadowink.pairs import PairSpec


@dataclass(frozen=True)
class Scene:
    name: str
    shadow: torch.Tensor        # (H, W) in [0, 1]
    object_rgba: torch.Tensor   # (4, H, W) premultiplied


@dataclass(frozen=True)
class Parts:
    bundle: Any                 # models.registry.SD2Bundle, UNet already built and loaded
    schedule: diffusion.Schedule
    pairs: PairSpec


@dataclass(frozen=True)
class RenderSpec:
    sample: diffusion.SampleSpec
    ink_low: float
    ink_high: float


@dataclass(frozen=True)
class Drawn:
    seed: int
    raw: Path
    lines: Path
    composite: Path
    ink_share: float            # ink coverage of the paper outside shadow and object
    ink_on_shadow: float        # ink coverage inside the visible shadow


def sample_dir_name(checkpoint: Path, sample: diffusion.SampleSpec, all_subjects: bool, label: str) -> str:
    return f"{checkpoint.stem}_{sample.tag}" + ("_all" if all_subjects else "") + (f"_{label}" if label else "")


def load_scene(directory: Path, device: torch.device | str) -> Scene:
    layers = load_layers(directory)
    rgba = torch.from_numpy(layers.object_rgba).to(device).float().permute(2, 0, 1) / 255.0
    shadow = torch.from_numpy(layers.shadow).to(device).float() / 255.0
    return Scene(name=str(layers.source["name"]), shadow=shadow, object_rgba=rgba)


def draw_scene(parts: Parts, scene: Scene, prompt: str, seeds: Sequence[int], spec: RenderSpec,
               out_dir: Path) -> list[Drawn]:
    vae, unet = parts.bundle.vae, parts.bundle.unet
    device = scene.shadow.device
    condition_image = ink.scene_condition(scene.shadow, scene.object_rgba[3], parts.pairs, parts.pairs.size)
    condition = diffusion.encode_image(vae, condition_image[None])
    text = diffusion.encode_text(parts.bundle, [prompt])
    null_text = diffusion.encode_text(parts.bundle, [""])
    visible = scene.shadow * (1 - scene.object_rgba[3])
    paper = (1 - scene.shadow) * (1 - scene.object_rgba[3])
    drawn = []
    for seed in seeds:
        generator = torch.Generator(device=device).manual_seed(int(seed))
        latents = diffusion.sample(unet, parts.schedule, condition, text, null_text, spec.sample, generator)
        raw = diffusion.decode_image(vae, latents)[0]
        coverage = ink.extract_ink(raw, spec.ink_low, spec.ink_high)
        full = ink.resize(coverage, scene.shadow.shape[-1])[0]
        paths = {kind: out_dir / f"s{seed}_{kind}.png" for kind in ("raw", "lines", "composite")}
        save_png(raw, paths["raw"])
        save_png(ink.lines_only(coverage, parts.pairs.ink), paths["lines"])
        save_png(ink.composite(coverage, scene.shadow, scene.object_rgba,
                               parts.pairs.shadow_gray, parts.pairs.ink), paths["composite"])
        drawn.append(Drawn(
            seed=int(seed), raw=paths["raw"], lines=paths["lines"], composite=paths["composite"],
            ink_share=float((full * paper).sum() / paper.sum().clamp_min(1)),
            ink_on_shadow=float((full * visible).sum() / visible.sum().clamp_min(1)),
        ))
    return drawn
