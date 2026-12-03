"""Training pairs for the bar-picture module: a face photo and its line halftone (``stripes.bars``).

The module (``shadowink.cond_unet`` on SD2 base, trained by the team) learns the conversion the rule does, so at
inference a generated portrait goes in and the model, not the rule, draws the bar picture.

Contract
--------
``face_files(directory) -> list[Path]``: the image files under ``directory``, sorted by name.
``BarPairDataset(files, size, tone, layout, prompt, seed, length, cast=None)``:
``dataset[n] -> {"condition": (3, S, S), "target": (3, S, S), "prompt": str}``, floats in [0, 1]. ``condition``
is the photo after ``stripes.faces.prepared_colour`` (mirrored half of the time), ``target`` its
``colour_bar_layout``. Item ``n`` depends only on ``(seed, n)``; nothing is stored.
``pair(path, size, tone, style, mirror=False, box=None) -> (condition, target)`` as float32 arrays (3, S, S).
``style`` is a ``BarLayoutSpec`` (target = ``colour_bar_layout``) or a ``wavebands.WaveSpec`` (condition = the
photo made red-free, target = ``wave_bands``). ``style_from(experiment) -> style`` reads ``layout`` or
``waveform`` from the experiment settings. ``box`` crops the file first (left, top, right, bottom px).
``cast`` = (colour (3,), amount): the photo is mixed that much toward the colour first (coloured light).
``CastSpec(prob, amount, green, blue)``: how the dataset draws a cast: with ``prob`` a red-free colour with
green and blue from the given ranges, mixed in by an amount from ``amount``. Without it no cast is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from shadowgen.stripes.bars import BarLayoutSpec, colour_bar_layout
from shadowgen.stripes.faces import prepared_colour
from shadowgen.stripes.wavebands import WaveSpec, red_free, wave_bands

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def face_files(directory: Path) -> list[Path]:
    return sorted(p for p in Path(directory).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def style_from(experiment: Mapping):
    if "waveform" in experiment:
        return WaveSpec.from_mapping(experiment["waveform"])
    return BarLayoutSpec.from_mapping(experiment["layout"])


@dataclass(frozen=True)
class CastSpec:
    prob: float
    amount: tuple[float, float]
    green: tuple[float, float]
    blue: tuple[float, float]

    @classmethod
    def from_mapping(cls, m: Mapping) -> "CastSpec":
        return cls(float(m["prob"]), tuple(m["amount"]), tuple(m["green"]), tuple(m["blue"]))

    def draw(self, rng: np.random.Generator):
        """Always consumes the same random numbers, so item ``n`` stays a function of ``(seed, n)``."""
        u, amount, g, b = rng.random(), rng.uniform(*self.amount), rng.uniform(*self.green), rng.uniform(*self.blue)
        return (np.array([0.0, g, b], dtype=np.float32), float(amount)) if u < self.prob else None


def pair(path: Path, size: int, tone: Mapping, style, mirror: bool = False, box=None,
         cast=None) -> tuple[np.ndarray, np.ndarray]:
    condition = prepared_colour(path, size, tone, box)
    if cast is not None:
        colour, amount = cast
        condition = (1 - amount) * condition + amount * colour[:, None, None]
    if mirror:
        condition = np.ascontiguousarray(condition[:, :, ::-1])
    if isinstance(style, WaveSpec):
        condition = red_free(condition)
        return condition, wave_bands(condition, style)
    return condition.astype(np.float32), colour_bar_layout(condition, style).astype(np.float32)


class BarPairDataset(Dataset):
    def __init__(self, files: Sequence[Path], size: int, tone: Mapping, layout, prompt: str,
                 seed: int, length: int, cast: "CastSpec | None" = None):
        self.cast = cast
        self.files, self.size, self.tone, self.layout = list(files), size, dict(tone), layout
        self.prompt, self.seed, self.length = prompt, seed, length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, n: int) -> dict:
        rng = np.random.default_rng([self.seed, n])
        path = self.files[int(rng.integers(len(self.files)))]
        mirror = bool(rng.integers(2))
        cast = None if self.cast is None else self.cast.draw(rng)
        condition, target = pair(path, self.size, self.tone, self.layout, mirror, cast=cast)
        return {"condition": torch.from_numpy(condition), "target": torch.from_numpy(target), "prompt": self.prompt}
