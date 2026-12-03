"""Stateless training dataset over Quick, Draw! pairs.

Contract
--------
``PairDataset(sketches, subjects, spec, prompt_template, seed, length)``
    ``sketches[i]`` is a list of strokes and ``subjects[i]`` its subject name.
    ``dataset[n]`` -> ``{"condition": (3, S, S), "target": (3, S, S), "prompt": str}``, floats in
    [0, 1]. Item ``n`` depends only on ``(seed, n)``: the sketch and its augmentation are drawn
    from ``default_rng([seed, n])``, redrawing until a sketch is accepted. Nothing is stored.
``load_sketches(directory, categories) -> (sketches, subjects)``
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from shadowgen.shadowink.pairs import Pair, PairSpec, render_pair
from shadowgen.shadowink.quickdraw import read_category


def load_sketches(directory: Path, categories: Sequence[str]) -> tuple[list, list[str]]:
    sketches, subjects = [], []
    for category in categories:
        loaded = read_category(directory, category)
        sketches.extend(loaded)
        subjects.extend([category] * len(loaded))
    return sketches, subjects


MAX_ATTEMPTS = 1000   # draw_pair gives up instead of looping forever on an over-strict spec


def draw_pair(sketches: Sequence, spec: PairSpec, rng: np.random.Generator) -> tuple[int, Pair]:
    for _ in range(MAX_ATTEMPTS):
        index = int(rng.integers(len(sketches)))
        pair = render_pair(sketches[index], spec, rng)
        if pair is not None:
            return index, pair
    raise RuntimeError(f"no sketch accepted in {MAX_ATTEMPTS} tries; the pair limits reject everything")


def _rgb(gray: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(gray.astype(np.float32) / 255.0)[None].repeat(3, 1, 1)


class PairDataset(Dataset):
    def __init__(self, sketches: Sequence, subjects: Sequence[str], spec: PairSpec,
                 prompt_template: str, seed: int, length: int):
        self.sketches, self.subjects, self.spec = sketches, subjects, spec
        self.prompt_template, self.seed, self.length = prompt_template, seed, length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, n: int) -> dict:
        index, pair = draw_pair(self.sketches, self.spec, np.random.default_rng([self.seed, n]))
        return {
            "condition": _rgb(pair.condition),
            "target": _rgb(pair.target),
            "prompt": self.prompt_template.format(subject=self.subjects[index]),
        }
