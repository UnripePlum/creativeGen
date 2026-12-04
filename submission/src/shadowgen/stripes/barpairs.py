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
photo made free of one channel, target = ``wave_bands``). ``style_from(experiment) -> style`` reads ``layout`` or
``waveform`` from the experiment settings. ``box`` crops the file first (left, top, right, bottom px).
``cast`` = (colour (3,), amount, family id): the photo is mixed that much toward the colour first (coloured
light) and, for a ``WaveSpec``, drawn in that stroke family of ``stripes.wavebands`` (red-free without a cast).
``CastSpec(prob, amount, strong, weak)``: how the dataset draws a cast: with ``prob`` a random family and a
light that fits it (absent channel 0 and the other two from ``strong``; or dominant channel 1 and the other
two from ``weak``), mixed in by an amount from ``amount``.
Dataset items also carry ``"family"`` (int), so the trainer can name the stroke colours in the prompt.
``Source(files, share, place, auto_prob)``: one group of training photos. ``share`` = how often an item comes
from it; ``place`` = (lo, hi) scale range for ``faces.placed_colour`` (photos cut tight around the object) or
None for ``prepared_colour``; ``auto_prob`` = how often the light and family are chosen from the photo by
``stripes.autocast`` (as at inference; the object is then centred) instead of drawn by ``CastSpec``.
``BarPairDataset(..., sources=[Source, ...], auto=AutoCastSpec)``: ``files`` is then unused.
``pair_of(photo, style, mirror, cast)`` = ``pair`` from an already prepared photo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from shadowgen.stripes.bars import BarLayoutSpec, colour_bar_layout
from shadowgen.stripes.autocast import AutoCastSpec, auto_cast
from shadowgen.stripes.faces import placed_colour, prepared_colour
from shadowgen.stripes.wavebands import FAMILIES, RED_FREE, WaveSpec, constrain, wave_bands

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
    strong: tuple[float, float]
    weak: tuple[float, float]

    @classmethod
    def from_mapping(cls, m: Mapping) -> "CastSpec":
        return cls(float(m["prob"]), tuple(m["amount"]), tuple(m["strong"]), tuple(m["weak"]))

    def draw(self, rng: np.random.Generator):
        """Always consumes the same random numbers, so item ``n`` stays a function of ``(seed, n)``."""
        u, amount, family = rng.random(), rng.uniform(*self.amount), int(rng.integers(len(FAMILIES)))
        strong, weak = rng.uniform(*self.strong, size=3), rng.uniform(*self.weak, size=3)
        fam = FAMILIES[family]
        colour = strong.copy() if fam.kind == "absent" else weak.copy()
        colour[fam.channel] = 0.0 if fam.kind == "absent" else 1.0
        return (colour.astype(np.float32), float(amount), family) if u < self.prob else None


def pair_of(photo: np.ndarray, style, mirror: bool = False, cast=None) -> tuple[np.ndarray, np.ndarray]:
    condition = photo
    if cast is not None:
        condition = (1 - cast[1]) * condition + cast[1] * cast[0][:, None, None]
    if mirror:
        condition = np.ascontiguousarray(condition[:, :, ::-1])
    if isinstance(style, WaveSpec):
        family = RED_FREE if cast is None else int(cast[2])
        condition = constrain(condition, family, style.pure)
        return condition, wave_bands(condition, style, family)
    return condition.astype(np.float32), colour_bar_layout(condition, style).astype(np.float32)


def pair(path: Path, size: int, tone: Mapping, style, mirror: bool = False, box=None,
         cast=None) -> tuple[np.ndarray, np.ndarray]:
    return pair_of(prepared_colour(path, size, tone, box), style, mirror, cast)


@dataclass(frozen=True)
class Source:
    files: tuple[Path, ...]
    share: float = 1.0
    place: tuple[float, float] | None = None
    auto_prob: float = 0.0


class BarPairDataset(Dataset):
    def __init__(self, files: Sequence[Path], size: int, tone: Mapping, layout, prompt: str,
                 seed: int, length: int, cast: "CastSpec | None" = None,
                 sources: Sequence[Source] | None = None, auto: AutoCastSpec | None = None):
        self.cast, self.auto = cast, auto
        self.sources = list(sources) if sources else [Source(tuple(files))]
        shares = np.array([s.share for s in self.sources], dtype=np.float64)
        self.shares = shares / shares.sum()
        self.size, self.tone, self.layout = size, dict(tone), layout
        self.prompt, self.seed, self.length = prompt, seed, length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, n: int) -> dict:
        rng = np.random.default_rng([self.seed, n])
        source = self.sources[0] if len(self.sources) == 1 else self.sources[int(rng.choice(len(self.sources), p=self.shares))]
        path = source.files[int(rng.integers(len(source.files)))]
        mirror = bool(rng.integers(2))
        cast = None if self.cast is None else self.cast.draw(rng)
        if source.place is None and not source.auto_prob:
            photo = prepared_colour(path, self.size, self.tone)
        else:
            use_auto = self.auto is not None and rng.random() < source.auto_prob
            scale, x, y = rng.uniform(*source.place) if source.place else 1.0, rng.random(), rng.random()
            if use_auto:
                x = y = 0.5                     # autocast reads the subject from the middle of the frame
            photo = (placed_colour(path, self.size, self.tone, float(scale), float(x), float(y)) if source.place
                     else prepared_colour(path, self.size, self.tone))
            if use_auto:
                cast = auto_cast(photo, self.auto)
        condition, target = pair_of(photo, self.layout, mirror, cast)
        return {"condition": torch.from_numpy(np.ascontiguousarray(condition, dtype=np.float32)),
                "target": torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)), "prompt": self.prompt,
                "family": RED_FREE if cast is None else int(cast[2])}
