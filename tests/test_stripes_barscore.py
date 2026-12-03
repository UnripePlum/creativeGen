"""Scores for bar pictures: the numpy scores and their differentiable versions agree."""
import numpy as np
import torch

from shadowgen.stripes import barloss, barscore


def _pair(seed: int = 0, n: int = 64):
    rng = np.random.default_rng(seed)
    face = barscore._blur(rng.random((n, n)), 4.0)
    face = np.stack([face, face * 0.8, face * 0.6]).astype(np.float32)
    pic = (rng.random((3, n, n)) < face).astype(np.float32)      # random dither: carries the tone, no outline
    return pic, face


def test_same_picture_scores_one():
    _, face = _pair()
    assert barscore.tone(face, face, 2.0) > 0.999
    assert barscore.structure(face, face) > 0.999


def test_dither_shows_small_and_hides_large():
    pic, face = _pair()
    assert barscore.tone(pic, face, 4.0) > 0.5
    assert barscore.structure(pic, face) < 0.3


def test_shrunk_size_and_mean():
    pic, _ = _pair()
    small = barscore.shrunk(pic, 16)
    assert small.shape == (3, 16, 16)
    assert abs(float(small.mean()) - float(pic.mean())) < 1e-4


def test_torch_structure_matches_numpy_away_from_borders():
    pic, face = _pair()
    got = float(barloss.structure(torch.from_numpy(pic)[None], torch.from_numpy(face)[None]))
    assert abs(got - barscore.structure(pic, face)) < 0.05      # borders are padded differently


def test_reveal_is_one_for_the_portrait_itself():
    _, face = _pair()
    f = torch.from_numpy(face)[None]
    assert float(barloss.reveal(f, f, [2.0, 4.0])) > 0.999
